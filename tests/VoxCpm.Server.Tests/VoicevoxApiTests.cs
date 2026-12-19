using System.Net;
using System.Security.Cryptography;
using System.Text;
using System.Text.Json.Nodes;
using VoxCpm.Audio;
using VoxCpm.Server.Voicevox;

namespace VoxCpm.Server.Tests;

/// <summary>The VOICEVOX ENGINE compatible API (--voicevox), as the VOICEVOX editor calls it.</summary>
public class VoicevoxApiTests
{
    private static Task<TestServer> Start(ISpeechEngine? main = null, string? apiKey = null, Action<string>? moreVoices = null) =>
        TestServer.StartAsync(
            apiKey: apiKey,
            prepareVoices: dir =>
            {
                TestServer.WriteWav(Path.Combine(dir, "alice.wav"));
                TestServer.WriteWav(Path.Combine(dir, "bob.wav"));
                File.WriteAllText(Path.Combine(dir, "bob.txt"), "ボブの書き起こし");
                moreVoices?.Invoke(dir);
            },
            voicevox: new VoicevoxOptions { EngineVersion = "9.8.7", LicenseDir = Path.Combine(AppContext.BaseDirectory, "no-such-dir") },
            mainEngine: main);

    private static async Task<JsonArray> Speakers(TestServer s) =>
        JsonNode.Parse(await s.Client.GetStringAsync("/speakers"))!.AsArray();

    private static async Task<int> StyleId(TestServer s, string voice)
    {
        var speaker = (await Speakers(s)).First(x => (string)x!["name"]! == voice)!;
        return (int)speaker["styles"]![0]!["id"]!;
    }

    private static async Task<JsonObject> AudioQuery(TestServer s, string text, int style)
    {
        var r = await s.Client.PostAsync($"/audio_query?text={Uri.EscapeDataString(text)}&speaker={style}", null);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        return JsonNode.Parse(await r.Content.ReadAsStringAsync())!.AsObject();
    }

    private static Task<HttpResponseMessage> Synthesis(TestServer s, JsonObject query, int style) =>
        s.PostJsonAsync($"/synthesis?speaker={style}", query.ToJsonString());

    [Fact]
    public async Task VersionAndManifest()
    {
        await using var s = await Start();
        Assert.Equal("9.8.7", JsonNode.Parse(await s.Client.GetStringAsync("/version"))!.GetValue<string>());
        var manifest = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!;
        Assert.Equal("VoxCPM2", (string?)manifest["name"]);
        Assert.Equal(48000, (int)manifest["default_sampling_rate"]!);
        // Applied to the finished speech (VoxCPM2 has no control over its pace or pitch).
        foreach (var feature in new[] { "adjust_speed_scale", "adjust_pitch_scale", "adjust_intonation_scale", "adjust_volume_scale", "adjust_pause_length", "interrogative_upspeak" })
            Assert.True((bool)manifest["supported_features"]![feature]!, feature);
        // Off unless the settings turn them on (see VoicevoxMoraTests / VoicevoxSongTests).
        Assert.False((bool)manifest["supported_features"]!["adjust_mora_pitch"]!);
        Assert.False((bool)manifest["supported_features"]!["adjust_phoneme_length"]!);
        Assert.False((bool)manifest["supported_features"]!["sing"]!);
        Assert.False((bool)manifest["supported_features"]!["synthesis_morphing"]!);
        Assert.StartsWith("iVBORw0KGgo", (string?)manifest["icon"]);  // PNG
        var terms = (string?)manifest["terms_of_service"] ?? "";
        Assert.Contains("VoxCPM2", terms);
        Assert.DoesNotContain("Irodori-TTS（", terms);   // the other engine's terms are not carried over
        Assert.NotEmpty(manifest["update_infos"]!.AsArray());
    }

    [Fact]
    public void TheEngineIsNotTheIrodoriEngine()
    {
        // VOICEVOX tells engines apart by uuid (and starts each on its port): both engines can be installed together.
        var manifest = VoicevoxManifest.Packaged();
        Assert.Equal("d9f93ea5-5910-44c5-853d-963b042722cf", (string?)manifest["uuid"]);
        Assert.NotEqual("955137e4-328e-43b3-b97d-86a1692f25d6", (string?)manifest["uuid"]);
        Assert.NotEqual(50121, (int)manifest["port"]!);
        Assert.Equal("voxcpm-tts-server.exe --voicevox", (string?)manifest["command"]);

        // Speakers of the same file name are other characters than Irodori-TTS's.
        var irodori = SHA1.HashData(Encoding.UTF8.GetBytes("irodori-tts-csharp/voicevox/speaker/女声1"));
        Assert.DoesNotContain(Convert.ToHexString(irodori, 0, 4).ToLowerInvariant(), VoicevoxCatalog.SpeakerUuid("女声1"));
    }

    [Fact]
    public async Task Speakers_AreTheVoicesWithReferenceAudio()
    {
        await using var s = await Start(moreVoices: dir =>
            File.WriteAllText(Path.Combine(dir, "carol.json"), """{"style": "落ち着いた女性", "seed": 7}"""));
        var speakers = await Speakers(s);
        // "none" and the designed voice "carol" (a new voice each time) are left out.
        Assert.Equal(new[] { "alice", "bob" }, speakers.Select(x => (string)x!["name"]!));
        var styles = speakers[0]!["styles"]!.AsArray();
        Assert.Equal("ノーマル", (string?)Assert.Single(styles)!["name"]);
        Assert.Equal("talk", (string?)styles[0]!["type"]);
        var ids = speakers.SelectMany(x => x!["styles"]!.AsArray()).Select(x => (int)x!["id"]!).ToList();
        Assert.Equal(ids.Count, ids.Distinct().Count());

        // Ids and UUIDs do not change between calls (or restarts: they come from the names).
        var again = await Speakers(s);
        Assert.Equal(speakers.ToJsonString(), again.ToJsonString());
        Assert.Equal(VoicevoxCatalog.SpeakerUuid("alice"), (string?)speakers[0]!["speaker_uuid"]);

        var info = JsonNode.Parse(await s.Client.GetStringAsync($"/speaker_info?speaker_uuid={speakers[1]!["speaker_uuid"]}"))!;
        Assert.Single(info["style_infos"]!.AsArray());
        Assert.Equal(Convert.FromBase64String((string)info["portrait"]!)[..8], new byte[] { 0x89, 0x50, 0x4E, 0x47, 0x0D, 0x0A, 0x1A, 0x0A });
        Assert.Single(info["style_infos"]![0]!["voice_samples"]!.AsArray());  // the reference clip
        Assert.Contains("bob", (string?)info["policy"]);
        Assert.Contains("VoxCPM2", (string?)info["policy"]);
    }

    [Fact]
    public async Task AudioQuery_Synthesis_CarriesTheTextAndTheVoice()
    {
        await using var s = await Start(moreVoices: dir =>
            File.WriteAllText(Path.Combine(dir, "bob.json"), """{"style": "優しく", "cfg_value": 1.5}"""));
        int style = await StyleId(s, "bob");
        const string text = "今日は良い天気ですね。散歩に行きましょう！";
        var query = await AudioQuery(s, text, style);
        Assert.Equal(2, query["accent_phrases"]!.AsArray().Count);
        Assert.Equal("。", (string?)query["accent_phrases"]![0]!["pause_mora"]!["text"]);

        var r = await Synthesis(s, query, style);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Equal("audio/wav", r.Content.Headers.ContentType?.MediaType);
        var req = Assert.Single(s.Engine.Requests);
        Assert.Equal(text, req.Text);
        Assert.EndsWith("bob.wav", req.RefWav);
        Assert.EndsWith("bob.wav", req.PromptWav);
        Assert.Equal("ボブの書き起こし", req.PromptText);
        Assert.Equal("優しく", req.Style);              // the voice's .json
        Assert.Equal(1.5, req.CfgValue);
        Assert.Equal(10, req.InferenceTimesteps);       // standard quality: VoxCPM2's default
        Assert.Equal(VoicevoxCatalog.StableSeed(text, style), req.Seed);

        // The same query gives the same seed (VOICEVOX expects the same audio again).
        await Synthesis(s, query, style);
        Assert.Equal(s.Engine.Requests[0].Seed, s.Engine.Requests[1].Seed);
    }

    [Fact]
    public async Task AVoicesOwnSeedIsKept()
    {
        await using var s = await Start(moreVoices: dir =>
            File.WriteAllText(Path.Combine(dir, "alice.json"), """{"seed": 42}"""));
        int style = await StyleId(s, "alice");
        Assert.Equal(HttpStatusCode.OK, (await Synthesis(s, await AudioQuery(s, "テスト。", style), style)).StatusCode);
        Assert.Equal(42, Assert.Single(s.Engine.Requests).Seed);
    }

    [Fact]
    public async Task Synthesis_AppliesTheOutputSettings()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        var query = await AudioQuery(s, "テスト。", style);
        query["prePhonemeLength"] = 0.5;
        query["postPhonemeLength"] = 0.25;
        query["outputSamplingRate"] = 24000;
        query["outputStereo"] = true;
        query["volumeScale"] = 2.0;
        query["speedScale"] = 1.25;
        var r = await Synthesis(s, query, style);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        var wav = WavFile.Read(await r.Content.ReadAsStreamAsync());
        Assert.Equal(24000, wav.SampleRate);
        Assert.Equal(2, wav.Channels);
        // (0.5 s + the engine's 0.5 s + 0.25 s) ÷ 1.25, as VOICEVOX
        Assert.InRange(wav.Length, 24000 * 1.0 - 3, 24000 * 1.0 + 3);
        Assert.True(wav.Samples[0].Take(24000 * 38 / 100).All(x => x == 0));   // leading silence (0.4 s)
        Assert.True(wav.Samples[0].Max() > 0.45);                              // the 0.25 tone doubled
    }

    [Fact]
    public async Task LongText_IsSynthesizedInPiecesWithOneSeed()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        string text = string.Concat(Enumerable.Repeat("これは長い文章を分けて読むためのテストの文です。", 6));
        Assert.Equal(HttpStatusCode.OK, (await Synthesis(s, await AudioQuery(s, text, style), style)).StatusCode);
        Assert.True(s.Engine.Requests.Count > 1);
        Assert.Equal(text, string.Concat(s.Engine.Requests.Select(r => r.Text)));
        Assert.Single(s.Engine.Requests.Select(r => r.Seed).Distinct());
    }

    [Fact]
    public async Task EmptyQuery_GivesSilence()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        var query = await AudioQuery(s, "", style);
        Assert.Empty(query["accent_phrases"]!.AsArray());
        var r = await Synthesis(s, query, style);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Empty(s.Engine.Requests);
    }

    [Fact]
    public async Task UnknownStyle_Is404WithDetail()
    {
        await using var s = await Start();
        var r = await s.Client.PostAsync("/audio_query?text=a&speaker=12345", null);
        Assert.Equal(HttpStatusCode.NotFound, r.StatusCode);
        Assert.NotNull(JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]);
    }

    [Fact]
    public async Task MoraEndpoints_ReturnThePhrasesUnchanged()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        var phrases = (await AudioQuery(s, "こんにちは、世界。", style))["accent_phrases"]!.ToJsonString();
        foreach (var path in new[] { "/mora_data", "/mora_length", "/mora_pitch" })
        {
            var r = await s.PostJsonAsync($"{path}?speaker={style}", phrases);
            Assert.Equal(HttpStatusCode.OK, r.StatusCode);
            Assert.Equal(JsonNode.Parse(phrases)!.ToJsonString(), JsonNode.Parse(await r.Content.ReadAsStringAsync())!.ToJsonString());
        }
    }

    [Fact]
    public async Task Cors_AllowsTheEditor()
    {
        await using var s = await Start();
        var preflight = new HttpRequestMessage(HttpMethod.Options, "/synthesis?speaker=1");
        preflight.Headers.Add("Origin", "app://.");
        preflight.Headers.Add("Access-Control-Request-Method", "POST");
        preflight.Headers.Add("Access-Control-Request-Headers", "content-type");
        var r = await s.Client.SendAsync(preflight);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Equal("app://.", r.Headers.GetValues("Access-Control-Allow-Origin").Single());

        var local = new HttpRequestMessage(HttpMethod.Get, "/version");
        local.Headers.Add("Origin", "http://localhost:5173");
        r = await s.Client.SendAsync(local);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Equal("http://localhost:5173", r.Headers.GetValues("Access-Control-Allow-Origin").Single());
    }

    [Fact]
    public async Task OtherSites_AreRefused()
    {
        // A page elsewhere could send a "simple" request (text/plain, no preflight): it must not reach the model.
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        var query = await AudioQuery(s, "テスト。", style);
        foreach (var origin in new[] { "https://example.com", "null", "http://localhost.example.com" })
        {
            var simple = new HttpRequestMessage(HttpMethod.Post, $"/synthesis?speaker={style}")
            {
                Content = new StringContent(query.ToJsonString(), Encoding.UTF8, "text/plain"),
            };
            simple.Headers.Add("Origin", origin);
            var r = await s.Client.SendAsync(simple);
            Assert.Equal(HttpStatusCode.Forbidden, r.StatusCode);
            Assert.False(r.Headers.Contains("Access-Control-Allow-Origin"));

            var speech = new HttpRequestMessage(HttpMethod.Post, "/v1/audio/speech")
            {
                Content = new StringContent("""{"model":"voxcpm-tts","input":"a","voice":"alice"}""", Encoding.UTF8, "text/plain"),
            };
            speech.Headers.Add("Origin", origin);
            Assert.Equal(HttpStatusCode.Forbidden, (await s.Client.SendAsync(speech)).StatusCode);
        }
        Assert.Empty(s.Engine.Requests);

        // The server's own pages (the settings page) are its own origin.
        var own = new HttpRequestMessage(HttpMethod.Get, "/speakers");
        own.Headers.Add("Origin", s.Client.BaseAddress!.GetLeftPart(UriPartial.Authority));
        Assert.Equal(HttpStatusCode.OK, (await s.Client.SendAsync(own)).StatusCode);
    }

    [Fact]
    public async Task OtherHostNames_AreRefused()
    {
        // DNS rebinding: a name made to point at this PC is not one of the server's names. Also without --voicevox.
        await using var s = await TestServer.StartAsync();
        var r = new HttpRequestMessage(HttpMethod.Get, "/health");
        r.Headers.Host = "attacker.example";
        Assert.Equal(HttpStatusCode.Forbidden, (await s.Client.SendAsync(r)).StatusCode);
        var local = new HttpRequestMessage(HttpMethod.Get, "/health");
        local.Headers.Host = "localhost";
        Assert.Equal(HttpStatusCode.OK, (await s.Client.SendAsync(local)).StatusCode);

        await using var allowed = await TestServer.StartAsync(allowedHosts: ["tts.lan"]);
        var named = new HttpRequestMessage(HttpMethod.Get, "/health");
        named.Headers.Host = "tts.lan";
        Assert.Equal(HttpStatusCode.OK, (await allowed.Client.SendAsync(named)).StatusCode);
    }

    [Fact]
    public async Task ApiKey_CoversTheVoicevoxApi_ButNotThePreflight()
    {
        await using var s = await Start(apiKey: "secret");
        Assert.Equal(HttpStatusCode.Unauthorized, (await s.Client.GetAsync("/speakers")).StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await s.Client.PostAsync("/audio_query?text=a&speaker=1", null)).StatusCode);
        var withKey = new HttpRequestMessage(HttpMethod.Get, "/speakers");
        withKey.Headers.Authorization = new System.Net.Http.Headers.AuthenticationHeaderValue("Bearer", "secret");
        Assert.Equal(HttpStatusCode.OK, (await s.Client.SendAsync(withKey)).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await s.Client.GetAsync("/health")).StatusCode);

        var preflight = new HttpRequestMessage(HttpMethod.Options, "/speakers");
        preflight.Headers.Add("Origin", "app://.");
        preflight.Headers.Add("Access-Control-Request-Method", "GET");
        preflight.Headers.Add("Access-Control-Request-Headers", "authorization");
        var r = await s.Client.SendAsync(preflight);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.Equal("app://.", r.Headers.GetValues("Access-Control-Allow-Origin").Single());
    }

    [Theory]
    [InlineData("prePhonemeLength", 1e9)]
    [InlineData("postPhonemeLength", 31.0)]
    [InlineData("prePhonemeLength", -1.0)]
    [InlineData("volumeScale", -1.0)]
    [InlineData("outputSamplingRate", 1e12)]
    [InlineData("outputSamplingRate", 16001.0)]   // would need a multi-GB resampling kernel
    [InlineData("outputSamplingRate", 48001.0)]
    [InlineData("outputSamplingRate", 44100.5)]
    public async Task OutOfRangeSettings_Are422(string key, double value)
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        var query = await AudioQuery(s, "テスト。", style);
        query[key] = value;
        var r = await Synthesis(s, query, style);
        Assert.Equal((HttpStatusCode)422, r.StatusCode);
        Assert.NotNull(JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]);
        Assert.Empty(s.Engine.Requests);
    }

    [Fact]
    public async Task TooLongTextOrTooManyQueries_Are422()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        var query = await AudioQuery(s, "あ", style);
        query["accent_phrases"] = VoicevoxText.ToAccentPhrases(new string('あ', ServerApp.MaxInputChars + 1));
        Assert.Equal((HttpStatusCode)422, (await Synthesis(s, query, style)).StatusCode);

        var small = await AudioQuery(s, "あ", style);
        var many = new JsonArray(Enumerable.Range(0, VoicevoxApi.MaxMultiSynthesis + 1).Select(_ => (JsonNode)small.DeepClone()).ToArray());
        Assert.Equal((HttpStatusCode)422, (await s.PostJsonAsync($"/multi_synthesis?speaker={style}", many.ToJsonString())).StatusCode);
        Assert.Empty(s.Engine.Requests);
    }

    [Fact]
    public async Task MultiSynthesis_GivesAZipOfWavs()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        var queries = new JsonArray(await AudioQuery(s, "一つ目。", style), await AudioQuery(s, "二つ目。", style));
        var r = await s.PostJsonAsync($"/multi_synthesis?speaker={style}", queries.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        using var zip = new System.IO.Compression.ZipArchive(await r.Content.ReadAsStreamAsync());
        Assert.Equal(new[] { "001.wav", "002.wav" }, zip.Entries.Select(e => e.FullName));
        Assert.Equal(new[] { "一つ目。", "二つ目。" }, s.Engine.Requests.Select(q => q.Text));
    }

    [Fact]
    public async Task WhileTheModelLoads_TheEngineAnswersAndSynthesisWaits()
    {
        var loaded = new TaskCompletionSource<ISpeechEngine>(TaskCreationOptions.RunContinuationsAsynchronously);
        var fake = new FakeEngine();
        await using var s = await Start(main: new PendingEngine(loaded.Task, "voxcpm2", 48000));
        Assert.Equal(HttpStatusCode.OK, (await s.Client.GetAsync("/version")).StatusCode);
        int style = await StyleId(s, "alice");
        Assert.False(JsonNode.Parse(await s.Client.GetStringAsync($"/is_initialized_speaker?speaker={style}"))!.GetValue<bool>());
        Assert.Equal("loading", (string?)JsonNode.Parse(await s.Client.GetStringAsync("/health"))!["model_status"]);

        var synthesis = Synthesis(s, await AudioQuery(s, "まだかな。", style), style);
        var initialize = s.Client.PostAsync($"/initialize_speaker?speaker={style}", null);
        await Task.Delay(200);
        Assert.False(synthesis.IsCompleted);
        Assert.False(initialize.IsCompleted);
        loaded.SetResult(fake);
        Assert.Equal(HttpStatusCode.OK, (await synthesis).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await initialize).StatusCode);
        Assert.Single(fake.Requests);
        Assert.True(JsonNode.Parse(await s.Client.GetStringAsync($"/is_initialized_speaker?speaker={style}"))!.GetValue<bool>());
        Assert.Equal("loaded", (string?)JsonNode.Parse(await s.Client.GetStringAsync("/health"))!["model_status"]);
    }

    [Fact]
    public async Task AFailedLoad_IsReported()
    {
        var loaded = new TaskCompletionSource<ISpeechEngine>(TaskCreationOptions.RunContinuationsAsynchronously);
        await using var s = await Start(main: new PendingEngine(loaded.Task, "voxcpm2", 48000));
        int style = await StyleId(s, "alice");
        loaded.SetException(new HttpRequestException("no network"));
        var r = await Synthesis(s, await AudioQuery(s, "テスト。", style), style);
        Assert.Equal(HttpStatusCode.InternalServerError, r.StatusCode);
        Assert.Contains("no network", (string?)JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]);
        var init = await s.Client.PostAsync($"/initialize_speaker?speaker={style}", null);
        Assert.Equal(HttpStatusCode.InternalServerError, init.StatusCode);
        var health = JsonNode.Parse(await s.Client.GetStringAsync("/health"))!;
        Assert.Equal("failed", (string?)health["model_status"]);
        Assert.Equal("no network", (string?)health["model_error"]);
    }

    [Fact]
    public async Task ConnectWaves_RefusesUnrelatedSampleRates()
    {
        await using var s = await Start();
        string Wav(int rate)
        {
            using var m = new MemoryStream();
            WavFile.WritePcm16(m, [new float[100]], rate);
            return Convert.ToBase64String(m.ToArray());
        }
        var r = await s.PostJsonAsync("/connect_waves", new JsonArray(Wav(48000), Wav(16001)).ToJsonString());
        Assert.Equal((HttpStatusCode)422, r.StatusCode);
        // Common rates still mix.
        r = await s.PostJsonAsync("/connect_waves", new JsonArray(Wav(48000), Wav(44100)).ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
    }

    [Fact]
    public async Task ConnectWaves_JoinsThem()
    {
        await using var s = await Start();
        string Wav(int frames)
        {
            using var m = new MemoryStream();
            WavFile.WritePcm16(m, [new float[frames]], 24000);
            return Convert.ToBase64String(m.ToArray());
        }
        var r = await s.PostJsonAsync("/connect_waves", new JsonArray(Wav(100), Wav(50)).ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        var wav = WavFile.Read(await r.Content.ReadAsStreamAsync());
        Assert.Equal(150, wav.Length);
        Assert.Equal(24000, wav.SampleRate);
    }

    [Theory]
    [InlineData("こんにちは、世界。")]
    [InlineData("Hello world, this is a test.")]
    [InlineData("안녕하세요. 만나서 반갑습니다!")]
    [InlineData("あははっ🤭、それ本当？…😮‍💨まぁ、いいけど")]
    [InlineData("、先頭が句読点")]
    [InlineData("「かっこ」と   空白  ")]
    public void Text_SurvivesTheAccentPhrases(string text)
    {
        var phrases = VoicevoxText.ToAccentPhrases(text);
        Assert.Equal(text.Trim(), VoicevoxText.FromAccentPhrases(JsonNode.Parse(phrases.ToJsonString())));
        Assert.All(phrases, p => Assert.InRange((int)p!["accent"]!, 1, p["moras"]!.AsArray().Count));
    }

    [Fact]
    public void Kana_DropsTheAccentMarks()
    {
        var phrases = VoicevoxText.ToAccentPhrases("コンニチワ'/セ'カイ、", isKana: true);
        Assert.Equal("コンニチワセカイ、", VoicevoxText.FromAccentPhrases(phrases));
    }

    private static async Task<AudioData> SynthesisWav(TestServer s, JsonObject query, int style, string extra = "")
    {
        var r = await s.PostJsonAsync($"/synthesis?speaker={style}{extra}", query.ToJsonString());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        return WavFile.Read(new MemoryStream(await r.Content.ReadAsByteArrayAsync()));
    }

    private static double MedianF0(AudioData wav, double fromSeconds, double toSeconds)
    {
        var track = Prosody.EstimateF0(wav.Samples[0], wav.SampleRate);
        var hz = track.Hz.Where((h, i) => h > 0 && i * track.Hop >= fromSeconds * wav.SampleRate && i * track.Hop < toSeconds * wav.SampleRate)
            .OrderBy(h => h).ToList();
        return hz.Count == 0 ? 0 : hz[hz.Count / 2];
    }

    [Fact]
    public async Task PitchScale_MovesTheF0AsVoicevoxDoes()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        var query = await AudioQuery(s, "テスト。", style);
        query["prePhonemeLength"] = 0;
        query["postPhonemeLength"] = 0;
        Assert.InRange(MedianF0(await SynthesisWav(s, query, style), 0.1, 0.4), 435, 445);   // the fake engine's 440 Hz

        query["pitchScale"] = 0.1;   // log F0 × 2^0.1
        var wav = await SynthesisWav(s, query, style);
        Assert.Equal(24000, wav.Length);   // the timing is kept
        double expected = Math.Exp(Math.Log(440) * Math.Pow(2, 0.1));
        Assert.InRange(MedianF0(wav, 0.1, 0.4), expected * 0.97, expected * 1.03);

        // A flat tone has no intonation to scale.
        query["pitchScale"] = 0;
        query["intonationScale"] = 2.0;
        Assert.InRange(MedianF0(await SynthesisWav(s, query, style), 0.1, 0.4), 435, 445);
    }

    [Fact]
    public async Task InterrogativeUpspeak_RaisesTheEndOfAQuestion()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        var query = await AudioQuery(s, "そうですか？", style);
        Assert.True((bool)query["accent_phrases"]![0]!["is_interrogative"]!);
        query["prePhonemeLength"] = 0;
        query["postPhonemeLength"] = 0;
        var off = await SynthesisWav(s, query, style, "&enable_interrogative_upspeak=false");
        Assert.InRange(MedianF0(off, 0.4, 0.5), 435, 445);
        var on = await SynthesisWav(s, query, style, "&enable_interrogative_upspeak=true");
        Assert.InRange(MedianF0(on, 0.1, 0.3), 435, 445);
        Assert.InRange(MedianF0(on, 0.46, 0.5), 440 * 1.15, 440 * Math.Exp(0.3) * 1.03);
        Assert.Equal(off.Length, on.Length);
    }

    [Theory]
    [InlineData(1.0)]
    [InlineData(2.0)]
    [InlineData(0.5)]
    public void InterrogativeUpspeak_Lasts015Seconds_DividedBySpeed(double speed)
    {
        // VOICEVOX adds the rise to the query's morae before every length is ÷ speedScale: 0.15 s ÷ speed is heard.
        // Here the rise goes on before the time stretch, so it covers 0.15 s of the speech at the model's pace.
        const int rate = 48000;
        var tone = Enumerable.Range(0, rate).Select(i => (float)(0.5 * Math.Sin(2 * Math.PI * 220 * i / rate))).ToArray();
        var output = VoicevoxProsody.Apply(tone, rate, [new VoicevoxPhrase(10, false, true)], [],
            new VoicevoxProsodySettings { InterrogativeUpspeak = true, SpeedScale = speed });
        Assert.InRange(output.Length, rate / speed - 2, rate / speed + 2);
        // The frames raised by more than a tenth of the rise (+0.03 in ln F0): its last nine tenths.
        var f0 = Prosody.EstimateF0(output, rate);
        double raised = f0.Hz.Count(h => h > 220 * Math.Exp(0.03)) * f0.Hop / (double)rate;
        double expected = 0.9 * VoicevoxProsody.UpspeakSeconds / speed;
        Assert.InRange(raised, expected * 0.8 - 0.01, expected * 1.2 + 0.01);
    }

    [Fact]
    public async Task PauseLength_SetsThePauseBetweenSentences()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        // Two sentences long enough to be synthesized apart: the fake engine gives 0.5 s for each, with no silence.
        var query = await AudioQuery(s, new string('あ', 85) + "。" + new string('い', 85) + "。", style);
        query["prePhonemeLength"] = 0;
        query["postPhonemeLength"] = 0;
        Assert.Equal(48000, (await SynthesisWav(s, query, style)).Length);

        query["pauseLength"] = 0.3;
        var wav = await SynthesisWav(s, query, style);
        Assert.InRange(wav.Length, 48000 * 1.3 - 2, 48000 * 1.3 + 2);
        Assert.True(wav.Samples[0].Skip(24000 + 480).Take(14400 - 960).All(x => x == 0));   // the pause is silent

        query["pauseLengthScale"] = 2.0;    // after pauseLength, and both before speedScale (VOICEVOX's order)
        query["speedScale"] = 2.0;
        wav = await SynthesisWav(s, query, style);
        Assert.InRange(wav.Length, 48000 * 0.8 - 2, 48000 * 0.8 + 2);     // (1 s + 0.3 s × 2) ÷ 2

        query["pauseLength"] = null;   // the model's own pause (none here) × 2 is still none
        Assert.InRange((await SynthesisWav(s, query, style)).Length, 24000 - 2, 24000 + 2);
    }

    [Theory]
    [InlineData(0.5)]
    [InlineData(1.5)]
    [InlineData(2.0)]
    public async Task SpeedScale_StretchesTheSpeech(double speed)
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        var query = await AudioQuery(s, "こんにちは。", style);
        query["prePhonemeLength"] = 0.2;
        query["postPhonemeLength"] = 0.1;
        query["speedScale"] = speed;
        var wav = await SynthesisWav(s, query, style);
        // The model speaks once, at its own pace.
        Assert.Single(s.Engine.Requests);
        // Everything, the silence around the speech too, ÷ speed (VOICEVOX); the pitch stays.
        double expected = (0.2 + 0.5 + 0.1) / speed * 48000;
        Assert.InRange(wav.Length, expected - 3, expected + 3);
        double start = 0.2 / speed, length = 0.5 / speed;
        Assert.InRange(MedianF0(wav, start + length * 0.2, start + length * 0.8), 435, 445);
        Assert.True(wav.Samples[0].Take((int)(start * 48000) - 2).All(x => x == 0));
    }

    [Theory]
    [InlineData("pitchScale", 1.5)]
    [InlineData("intonationScale", -0.1)]
    [InlineData("pauseLengthScale", 11.0)]
    [InlineData("pauseLength", 31.0)]
    public async Task OutOfRangeProsody_Is422(string key, double value)
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        var query = await AudioQuery(s, "テスト。", style);
        query[key] = value;
        Assert.Equal((HttpStatusCode)422, (await Synthesis(s, query, style)).StatusCode);
        Assert.Empty(s.Engine.Requests);
    }

    [Fact]
    public void PauseMatching_PairsPausesWithTheSilencesInOrder()
    {
        // Three phrases of equal length; silences at 1/3 and 2/3 of the speech, and a breath inside the first phrase.
        var phrases = new[] { new VoicevoxPhrase(10, true, false), new VoicevoxPhrase(10, true, false), new VoicevoxPhrase(10, true, false) };
        var gaps = new List<(int, int)> { (4000, 5000), (31000, 36000), (64000, 70000) };
        var matched = VoicevoxProsody.MatchPauses(phrases, gaps, (0, 100000), 48000);
        Assert.Equal((31000, 36000), matched[0]);
        Assert.Equal((64000, 70000), matched[1]);
        Assert.Null(matched[2]);   // the last phrase's pause is after the speech
    }

    [Fact]
    public void GeneratedIcon_IsAPng()
    {
        var png = PngImage.VoiceIcon(12345, 64);
        Assert.Equal(new byte[] { 0x89, 0x50, 0x4E, 0x47 }, png[..4]);
        Assert.Equal(Encoding.ASCII.GetBytes("IEND"), png[^8..^4]);
    }

    [Fact]
    public void Resampling_UnrelatedRates_IsRefused()
    {
        Assert.Throws<ArgumentException>(() => AudioDsp.Resample(new float[10], 48000, 16001));
        Assert.Equal(16000, AudioDsp.Resample(new float[44100], 44100, 16000).Length);
    }
}
