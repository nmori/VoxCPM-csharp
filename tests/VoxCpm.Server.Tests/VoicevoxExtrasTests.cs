// Derived from Irodori-TTS-csharp (MIT License, Copyright (c) 2026 Aratako). See NOTICE.
using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using VoxCpm.Audio;
using VoxCpm.Server.Voicevox;

namespace VoxCpm.Server.Tests;

/// <summary>
/// The VOICEVOX API's user dictionary, resource URLs, voice libraries, English words in katakana and requests of the
/// wrong shape.
/// </summary>
public class VoicevoxExtrasTests
{
    private static Task<TestServer> Start(Action<string>? moreVoices = null) =>
        TestServer.StartAsync(
            prepareVoices: dir =>
            {
                TestServer.WriteWav(Path.Combine(dir, "alice.wav"));
                TestServer.WriteWav(Path.Combine(dir, "bob.wav"));
                File.WriteAllText(Path.Combine(dir, "bob.txt"), "ボブの書き起こし");
                moreVoices?.Invoke(dir);
            },
            voicevox: new VoicevoxOptions { EngineVersion = "9.8.7", LicenseDir = Path.Combine(AppContext.BaseDirectory, "no-such-dir") });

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

    [Theory]
    [InlineData("/multi_synthesis?speaker={0}")]
    [InlineData("/connect_waves")]
    [InlineData("/morphable_targets")]
    public async Task ListEndpoints_AnswerMalformedJsonWith422(string path)
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        var r = await s.PostJsonAsync(string.Format(System.Globalization.CultureInfo.InvariantCulture, path, style), "[1, ");
        Assert.Equal((HttpStatusCode)422, r.StatusCode);
        Assert.NotNull(JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]);
    }

    [Theory]
    [InlineData("[null]")]
    [InlineData("[1]")]
    [InlineData("[{}]")]
    public async Task ConnectWaves_RefusesItemsThatAreNotBase64Strings(string body)
    {
        await using var s = await Start();
        var r = await s.PostJsonAsync("/connect_waves", body);
        Assert.Equal((HttpStatusCode)422, r.StatusCode);
    }

    [Theory]
    [InlineData(0)]    // no sample size
    [InlineData(12)]   // one the reader does not decode
    public async Task ConnectWaves_RefusesAWavOfAnUnsupportedSampleSize(int bits)
    {
        await using var s = await Start();
        using var m = new MemoryStream();
        WavFile.WritePcm16(m, [new float[100]], 24000);
        string wav = Convert.ToBase64String(WithBitsPerSample(m.ToArray(), bits));
        var r = await s.PostJsonAsync("/connect_waves", new JsonArray(wav).ToJsonString());
        Assert.Equal((HttpStatusCode)422, r.StatusCode);
        Assert.Contains("WAV", (string?)JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]);
    }

    [Fact]
    public async Task SpeakerInfo_AsUrls_ServesTheFiles()
    {
        await using var s = await Start();
        var uuid = (string)(await Speakers(s))[0]!["speaker_uuid"]!;
        var info = JsonNode.Parse(await s.Client.GetStringAsync($"/speaker_info?speaker_uuid={uuid}&resource_format=url"))!;
        string portrait = (string)info["portrait"]!;
        Assert.StartsWith(s.Client.BaseAddress!.GetLeftPart(UriPartial.Authority) + "/_resources/", portrait);
        var png = await s.Client.GetAsync(portrait);
        Assert.Equal(HttpStatusCode.OK, png.StatusCode);
        Assert.Equal("image/png", png.Content.Headers.ContentType?.MediaType);
        Assert.Equal("max-age=2592000", png.Headers.CacheControl?.ToString());
        var bytes = await png.Content.ReadAsByteArrayAsync();
        Assert.EndsWith(Convert.ToHexStringLower(System.Security.Cryptography.SHA256.HashData(bytes)), portrait);

        var sample = (string)info["style_infos"]![0]!["voice_samples"]![0]!;
        var wav = WavFile.Read(new MemoryStream(await s.Client.GetByteArrayAsync(sample)));
        Assert.Equal(16000, wav.SampleRate);

        Assert.Equal(HttpStatusCode.NotFound, (await s.Client.GetAsync("/_resources/" + new string('0', 64))).StatusCode);
        Assert.Equal((HttpStatusCode)422, (await s.Client.GetAsync($"/speaker_info?speaker_uuid={uuid}&resource_format=png")).StatusCode);
        var manifest = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!;
        Assert.True((bool)manifest["supported_features"]!["return_resource_url"]!);
    }

    [Fact]
    public async Task UserDict_AddRewriteDelete_AndTheReadingReachesTheModel()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        var add = await s.Client.PostAsync("/user_dict_word?surface=VOICEVOX&pronunciation=ボイスボックス&accent_type=5&priority=7", null);
        Assert.Equal(HttpStatusCode.OK, add.StatusCode);
        string id = JsonNode.Parse(await add.Content.ReadAsStringAsync())!.GetValue<string>();
        var dict = JsonNode.Parse(await s.Client.GetStringAsync("/user_dict"))!;
        var word = dict[id]!;
        Assert.Equal("ＶＯＩＣＥＶＯＸ", (string?)word["surface"]);   // stored in full width, as VOICEVOX does
        Assert.Equal(7, (int)word["mora_count"]!);   // ボ・イ・ス・ボ・ッ・ク・ス
        Assert.Equal("固有名詞", (string?)word["part_of_speech_detail_1"]);

        // Half-width text matches the full-width surface; the reading is what the model gets.
        var query = await AudioQuery(s, "VOICEVOXで読む。", style);
        Assert.Equal("ボイスボックスで読む。", VoicevoxText.FromAccentPhrases(query["accent_phrases"]));
        await Synthesis(s, query, style);
        Assert.Equal("ボイスボックスで読む。", Assert.Single(s.Engine.Requests).Text);
        // Kana input is the reading already.
        var kana = JsonNode.Parse(await (await s.Client.PostAsync($"/accent_phrases?text={Uri.EscapeDataString("VOICEVOX")}&speaker={style}&is_kana=true", null)).Content.ReadAsStringAsync());
        Assert.Equal("VOICEVOX", VoicevoxText.FromAccentPhrases(kana));

        var put = new HttpRequestMessage(HttpMethod.Put, $"/user_dict_word/{id}?surface=VOICEVOX&pronunciation=ボイボ&accent_type=1");
        Assert.Equal(HttpStatusCode.NoContent, (await s.Client.SendAsync(put)).StatusCode);
        Assert.Equal("ボイボで読む。", VoicevoxText.FromAccentPhrases((await AudioQuery(s, "VOICEVOXで読む。", style))["accent_phrases"]));

        Assert.Equal(HttpStatusCode.NoContent, (await s.Client.DeleteAsync($"/user_dict_word/{id}")).StatusCode);
        Assert.Empty(JsonNode.Parse(await s.Client.GetStringAsync("/user_dict"))!.AsObject());
        Assert.Equal((HttpStatusCode)422, (await s.Client.DeleteAsync($"/user_dict_word/{id}")).StatusCode);
    }

    [Theory]
    [InlineData("surface=a&pronunciation=ひらがな&accent_type=0")]      // not katakana
    [InlineData("surface=a&pronunciation=キャァ&accent_type=0")]        // two small kana in a row
    [InlineData("surface=a&pronunciation=アイ&accent_type=3")]          // accent past the last mora
    [InlineData("surface=a&pronunciation=アイ&accent_type=1&priority=11")]
    [InlineData("surface=a&pronunciation=アイ&accent_type=1&word_type=ADVERB")]
    [InlineData("surface=a,b&pronunciation=ア,イ&accent_type=1")]
    public async Task UserDict_RefusesWhatVoicevoxRefuses(string query)
    {
        await using var s = await Start();
        Assert.Equal((HttpStatusCode)422, (await s.Client.PostAsync("/user_dict_word?" + query, null)).StatusCode);
        Assert.Empty(JsonNode.Parse(await s.Client.GetStringAsync("/user_dict"))!.AsObject());
    }

    [Fact]
    public async Task UserDict_ImportAsTheEditorSyncsIt()
    {
        await using var s = await Start();
        string id = Guid.NewGuid().ToString();
        JsonObject Word(string pronunciation) => new()
        {
            ["surface"] = "ｔｅｓｔ", ["priority"] = 5, ["context_id"] = 1348, ["part_of_speech"] = "名詞",
            ["part_of_speech_detail_1"] = "固有名詞", ["part_of_speech_detail_2"] = "一般", ["part_of_speech_detail_3"] = "*",
            ["inflectional_type"] = "*", ["inflectional_form"] = "*", ["stem"] = "*", ["yomi"] = pronunciation,
            ["pronunciation"] = pronunciation, ["accent_type"] = 1, ["mora_count"] = 3, ["accent_associative_rule"] = "*",
        };
        var r = await s.PostJsonAsync("/import_user_dict?override=true", new JsonObject { [id] = Word("テスト") }.ToJsonString());
        Assert.Equal(HttpStatusCode.NoContent, r.StatusCode);
        // Without override an existing word stays.
        await s.PostJsonAsync("/import_user_dict?override=false", new JsonObject { [id] = Word("テストー") }.ToJsonString());
        Assert.Equal("テスト", (string?)JsonNode.Parse(await s.Client.GetStringAsync("/user_dict"))![id]!["pronunciation"]);
        await s.PostJsonAsync("/import_user_dict?override=true", new JsonObject { [id] = Word("テストー") }.ToJsonString());
        Assert.Equal("テストー", (string?)JsonNode.Parse(await s.Client.GetStringAsync("/user_dict"))![id]!["pronunciation"]);

        Assert.Equal((HttpStatusCode)422, (await s.PostJsonAsync("/import_user_dict?override=true", new JsonObject { ["not-a-uuid"] = Word("テスト") }.ToJsonString())).StatusCode);
    }

    [Fact]
    public async Task UserDict_ReadingsThatMakeTheTextTooLongToSynthesize_Are422()
    {
        await using var s = await Start();
        int style = await StyleId(s, "alice");
        string pronunciation = new('ア', 4000);
        var word = new JsonObject
        {
            ["surface"] = "ａ", ["priority"] = 5, ["context_id"] = 1348, ["part_of_speech"] = "名詞",
            ["part_of_speech_detail_1"] = "固有名詞", ["part_of_speech_detail_2"] = "一般", ["part_of_speech_detail_3"] = "*",
            ["inflectional_type"] = "*", ["inflectional_form"] = "*", ["stem"] = "*", ["yomi"] = pronunciation,
            ["pronunciation"] = pronunciation, ["accent_type"] = 0, ["accent_associative_rule"] = "*",
        };
        var r = await s.PostJsonAsync("/import_user_dict?override=true", new JsonObject { [Guid.NewGuid().ToString()] = word }.ToJsonString());
        Assert.Equal(HttpStatusCode.NoContent, r.StatusCode);

        // One reading fits the synthesis limit; two do not, and the answer comes before any accent phrase is made.
        Assert.Equal(pronunciation, VoicevoxText.FromAccentPhrases((await AudioQuery(s, "a", style))["accent_phrases"]));
        foreach (var path in new[] { "/audio_query", "/accent_phrases" })
        {
            r = await s.Client.PostAsync($"{path}?text={new string('a', 2000)}&speaker={style}", null);
            Assert.Equal((HttpStatusCode)422, r.StatusCode);
            Assert.Contains(ServerApp.MaxInputChars.ToString(), (string?)JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]);
        }
        // Text without the word is not limited here (the synthesis checks its length).
        r = await s.Client.PostAsync($"/audio_query?text={new string('b', ServerApp.MaxInputChars + 1)}&speaker={style}", null);
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
    }

    [Fact]
    public void UserDict_IsKeptInItsFile_AndLongerWordsWin()
    {
        string file = Path.Combine(Path.GetTempPath(), "voxcpm-server-tests", Guid.NewGuid().ToString("N"), "dict.json");
        try
        {
            var dict = new VoicevoxUserDict(file);
            dict.Add("東京", "トーキョー", 0, null, null);
            dict.Add("東京都", "トーキョート", 0, "COMMON_NOUN", 3);
            var again = new VoicevoxUserDict(file);
            Assert.Null(again.LoadError);
            Assert.Equal(2, again.Read().Count);
            Assert.Equal("トーキョートと、トーキョー駅", again.Apply("東京都と、東京駅"));
        }
        finally
        {
            Directory.Delete(Path.GetDirectoryName(file)!, recursive: true);
        }
    }

    [Fact]
    public void UserDict_AWordThatCannotBeRead_IsLeftOutAlone_AndTheFileIsKept()
    {
        string file = Path.Combine(Path.GetTempPath(), "voxcpm-server-tests", Guid.NewGuid().ToString("N"), "dict.json");
        try
        {
            var dict = new VoicevoxUserDict(file);
            string good = dict.Add("東京", "トーキョー", 0, null, null);
            // A hand edit breaks one word, and another is not a word at all.
            var stored = JsonNode.Parse(File.ReadAllText(file))!.AsObject();
            var bad = stored[good]!.DeepClone().AsObject();
            bad["pronunciation"] = "ひらがな";
            string badId = Guid.NewGuid().ToString(), otherId = Guid.NewGuid().ToString();
            stored[badId] = bad;
            stored[otherId] = 3;
            string original = stored.ToJsonString();
            File.WriteAllText(file, original);

            var again = new VoicevoxUserDict(file);
            Assert.Equal(new[] { good }, again.Read().Select(w => w.Key));
            Assert.Equal("トーキョー駅", again.Apply("東京駅"));
            Assert.Contains("2 語", again.LoadError);
            Assert.Contains(badId, again.LoadError);
            Assert.Contains(otherId, again.LoadError);
            // The next change writes the file without them, so the file as it was is kept next to it.
            Assert.Equal(original, File.ReadAllText(file + ".bak"));
            again.Add("大阪", "オーサカ", 0, null, null);
            Assert.Equal(2, new VoicevoxUserDict(file).Read().Count);
            Assert.Equal(original, File.ReadAllText(file + ".bak"));

            // A file that is not JSON at all starts empty, and is kept too.
            File.WriteAllText(file, "{ not json");
            var broken = new VoicevoxUserDict(file);
            Assert.Empty(broken.Read());
            Assert.Contains("空の辞書", broken.LoadError);
            Assert.Equal("{ not json", File.ReadAllText(file + ".bak"));
        }
        finally
        {
            Directory.Delete(Path.GetDirectoryName(file)!, recursive: true);
        }
    }

    [Fact]
    public void UserDict_AChangeThatCannotBeSaved_ChangesNothing()
    {
        string file = Path.Combine(Path.GetTempPath(), "voxcpm-server-tests", Guid.NewGuid().ToString("N"), "dict.json");
        try
        {
            var dict = new VoicevoxUserDict(file);
            string id = dict.Add("東京", "トーキョー", 0, null, null);
            string saved = File.ReadAllText(file);
            // The temporary file cannot be written (a folder is in its place).
            Directory.CreateDirectory(file + ".tmp");

            void Unchanged()
            {
                Assert.Equal(new[] { id }, dict.Read().Select(w => w.Key));
                Assert.Equal("トーキョー駅とオーサカ", dict.Apply("東京駅とオーサカ"));
                Assert.Equal("トーキョーと大阪", dict.Apply("東京と大阪"));
                Assert.Equal(saved, File.ReadAllText(file));
            }
            Assert.NotNull(Throws(() => dict.Add("大阪", "オーサカ", 0, null, null)));
            Unchanged();
            Assert.NotNull(Throws(() => dict.Rewrite(id, "東京", "トキオ", 0, null, null)));
            Unchanged();
            Assert.NotNull(Throws(() => dict.Delete(id)));
            Unchanged();
            var import = new JsonObject { [Guid.NewGuid().ToString()] = dict.Read()[id]!.DeepClone() };
            import.First().Value!["surface"] = "大阪";
            Assert.NotNull(Throws(() => dict.Import(import, overwrite: true)));
            Unchanged();

            // Once the file can be written, the same request goes through once (no word left over from the failure).
            Directory.Delete(file + ".tmp");
            dict.Add("大阪", "オーサカ", 0, null, null);
            Assert.Equal(2, dict.Read().Count);
            Assert.Equal(2, new VoicevoxUserDict(file).Read().Count);
        }
        finally
        {
            Directory.Delete(Path.GetDirectoryName(file)!, recursive: true);
        }

        static Exception? Throws(Action action)
        {
            try
            {
                action();
                return null;
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return ex;
            }
        }
    }

    private const string LibraryUuid = "1b4a5d3c-7e1f-4c2b-9a0d-3f6e8c2b1a90";

    /// <summary>A .vvlib for this engine: its manifest and the files given (name → bytes).</summary>
    private static byte[] Vvlib(IReadOnlyDictionary<string, byte[]> files, string version = "1.0.0", string? engineUuid = null, string uuid = LibraryUuid)
    {
        using var m = new MemoryStream();
        using (var zip = new System.IO.Compression.ZipArchive(m, System.IO.Compression.ZipArchiveMode.Create, leaveOpen: true))
        {
            var manifest = new JsonObject
            {
                ["manifest_version"] = "0.15.0",
                ["name"] = "テストの声",
                ["version"] = version,
                ["uuid"] = uuid,
                ["brand_name"] = "VoxCPM2",
                ["engine_name"] = "VoxCPM2",
                ["engine_uuid"] = engineUuid ?? (string)VoicevoxManifest.Packaged()["uuid"]!,
            };
            using (var w = new StreamWriter(zip.CreateEntry("vvlib_manifest.json").Open())) w.Write(manifest.ToJsonString());
            foreach (var (name, bytes) in files)
            {
                using var e = zip.CreateEntry(name).Open();
                e.Write(bytes);
            }
        }
        return m.ToArray();
    }

    private static byte[] WavBytes()
    {
        string path = Path.Combine(Path.GetTempPath(), $"vvlib-{Guid.NewGuid():N}.wav");
        TestServer.WriteWav(path);
        var bytes = File.ReadAllBytes(path);
        File.Delete(path);
        return bytes;
    }

    /// <summary>A copy of a 16-bit PCM WAV (44-byte header) whose fmt chunk claims another sample size.</summary>
    private static byte[] WithBitsPerSample(byte[] wav, int bits)
    {
        wav = (byte[])wav.Clone();
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(wav.AsSpan(34), (ushort)bits);
        return wav;
    }

    private static Task<HttpResponseMessage> Install(TestServer s, byte[] vvlib, string uuid = LibraryUuid) =>
        s.Client.PostAsync($"/install_library/{uuid}", new ByteArrayContent(vvlib));

    [Fact]
    public async Task Library_InstallsAndRemovesItsVoices()
    {
        await using var s = await Start();
        var manifest = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!;
        Assert.True((bool)manifest["supported_features"]!["manage_library"]!);
        Assert.Equal("0.15.0", (string?)manifest["supported_vvlib_manifest_version"]);
        Assert.Empty(JsonNode.Parse(await s.Client.GetStringAsync("/downloadable_libraries"))!.AsArray());

        var png = Convert.FromBase64String("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==");
        var r = await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = WavBytes(), ["carol.png"] = png, ["dave.wav"] = WavBytes() }));
        Assert.Equal(HttpStatusCode.NoContent, r.StatusCode);
        Assert.Equal(new[] { "alice", "bob", "carol", "dave" }, (await Speakers(s)).Select(x => (string)x!["name"]!));
        Assert.True(File.Exists(Path.Combine(s.VoicesDir, "carol.png")));

        var installed = JsonNode.Parse(await s.Client.GetStringAsync("/installed_libraries"))!.AsObject();
        var library = installed[LibraryUuid]!;
        Assert.Equal("テストの声", (string?)library["name"]);
        Assert.Equal("1.0.0", (string?)library["version"]);
        Assert.True((bool)library["uninstallable"]!);
        Assert.Equal(new[] { "carol", "dave" }, library["speakers"]!.AsArray().Select(x => (string)x!["speaker"]!["name"]!).Order());
        Assert.StartsWith("http", (string?)library["speakers"]![0]!["speaker_info"]!["portrait"]);

        // A newer version replaces the older's files: dave is gone.
        r = await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = WavBytes() }, version: "1.1.0"));
        Assert.Equal(HttpStatusCode.NoContent, r.StatusCode);
        Assert.Equal(new[] { "alice", "bob", "carol" }, (await Speakers(s)).Select(x => (string)x!["name"]!));
        Assert.False(File.Exists(Path.Combine(s.VoicesDir, "carol.png")));

        r = await s.Client.PostAsync($"/uninstall_library/{LibraryUuid}", null);
        Assert.Equal(HttpStatusCode.NoContent, r.StatusCode);
        Assert.Equal(new[] { "alice", "bob" }, (await Speakers(s)).Select(x => (string)x!["name"]!));
        Assert.Empty(JsonNode.Parse(await s.Client.GetStringAsync("/installed_libraries"))!.AsObject());
        Assert.Equal(HttpStatusCode.NotFound, (await s.Client.PostAsync($"/uninstall_library/{LibraryUuid}", null)).StatusCode);
    }

    [Fact]
    public async Task Library_ThatIsNotOneForThisEngine_Is422AndChangesNothing()
    {
        await using var s = await Start();
        var wav = WavBytes();
        var before = Directory.GetFiles(s.VoicesDir).Order().ToList();
        async Task Rejected(byte[] body, string uuid = LibraryUuid)
        {
            var r = await Install(s, body, uuid);
            Assert.Equal(HttpStatusCode.UnprocessableEntity, r.StatusCode);
            Assert.NotEmpty((string?)JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"] ?? "");
        }
        await Rejected("not a zip"u8.ToArray());
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }, engineUuid: "c7b58856-bd56-4aa1-afb7-b8415f824b06"));   // VOICEVOX ENGINE's
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }), uuid: "2c4a5d3c-7e1f-4c2b-9a0d-3f6e8c2b1a90");     // not its uuid
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }, version: "v1"));
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["../carol.wav"] = wav }));
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["sub/carol.wav"] = wav }));
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.exe"] = wav, ["dave.wav"] = wav }));
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.png"] = wav }));                      // no voice
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = "RIFF"u8.ToArray() }));        // not a WAV
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = WithBitsPerSample(wav, 0) })); // no sample size
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["alice.wav"] = wav }));                       // the folder's own voice
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["alice.txt"] = "別の書き起こし"u8.ToArray(), ["carol.wav"] = wav }));   // ... its transcript
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["Bob.json"] = "{}"u8.ToArray(), ["carol.wav"] = wav }));          // ... its options
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.txt"] = "書き起こし"u8.ToArray() }));                       // no clip
        Assert.Equal(before, Directory.GetFiles(s.VoicesDir).Order().ToList());
        Assert.Empty(JsonNode.Parse(await s.Client.GetStringAsync("/installed_libraries"))!.AsObject());

        // Nor may a second library take the first one's voice.
        Assert.Equal(HttpStatusCode.NoContent, (await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }))).StatusCode);
        const string other = "3d4a5d3c-7e1f-4c2b-9a0d-3f6e8c2b1a90";
        await Rejected(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }, uuid: other), other);
    }

    /// <summary>Overwrite a field of the entry <paramref name="name"/>'s local and central headers in a ZIP.</summary>
    private static byte[] PatchEntry(byte[] zip, string name, int localOffset, int centralOffset, uint value, int size)
    {
        zip = (byte[])zip.Clone();
        var nameBytes = Encoding.UTF8.GetBytes(name);
        void Write(int at)
        {
            if (size == 2) System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(zip.AsSpan(at), (ushort)value);
            else System.Buffers.Binary.BinaryPrimitives.WriteUInt32LittleEndian(zip.AsSpan(at), value);
        }
        int patched = 0;
        for (int i = 0; i + 46 <= zip.Length; i++)
        {
            if (zip[i] != 0x50 || zip[i + 1] != 0x4B) continue;
            if (zip[i + 2] == 3 && zip[i + 3] == 4 && zip.AsSpan(i + 30).StartsWith(nameBytes) && BitConverter.ToUInt16(zip, i + 26) == nameBytes.Length)
            {
                Write(i + localOffset);
                patched++;
            }
            else if (zip[i + 2] == 1 && zip[i + 3] == 2 && zip.AsSpan(i + 46).StartsWith(nameBytes) && BitConverter.ToUInt16(zip, i + 28) == nameBytes.Length)
            {
                Write(i + centralOffset);
                patched++;
            }
        }
        Assert.Equal(2, patched);
        return zip;
    }

    [Fact]
    public async Task Library_WithAnEnormousManifest_Is422BeforeItIsRead()
    {
        await using var s = await Start();
        var wav = WavBytes();
        // A manifest of 2 MiB (whitespace, so it would parse): too large as declared, and when its declared size lies.
        var body = Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav });
        using (var m = new MemoryStream())
        {
            m.Write(body);
            using (var zip = new System.IO.Compression.ZipArchive(m, System.IO.Compression.ZipArchiveMode.Update, leaveOpen: true))
            {
                var entry = zip.GetEntry("vvlib_manifest.json")!;
                string json;
                using (var r = new StreamReader(entry.Open())) json = r.ReadToEnd();
                entry.Delete();
                using var w = new StreamWriter(zip.CreateEntry("vvlib_manifest.json").Open());
                w.Write(new string(' ', VoicevoxLibraries.MaxManifestBytes * 2));
                w.Write(json);
            }
            body = m.ToArray();
        }
        foreach (var vvlib in new[] { body, PatchEntry(body, "vvlib_manifest.json", 22, 24, 100, 4) })
        {
            var r = await Install(s, vvlib);
            Assert.Equal(HttpStatusCode.UnprocessableEntity, r.StatusCode);
        }
        Assert.False(File.Exists(Path.Combine(s.VoicesDir, "carol.wav")));
    }

    [Fact]
    public async Task Library_WithAnEntryThatCannotBeUnpacked_Is422AndChangesNothing()
    {
        await using var s = await Start();
        var before = Directory.GetFiles(s.VoicesDir).Order().ToList();
        // Its compression method made BZip2 (12), which System.IO.Compression does not unpack.
        var body = PatchEntry(Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = WavBytes() }), "carol.wav", 8, 10, 12, 2);
        var r = await Install(s, body);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, r.StatusCode);
        Assert.Contains("carol.wav", (string?)JsonNode.Parse(await r.Content.ReadAsStringAsync())!["detail"]);
        Assert.Equal(before, Directory.GetFiles(s.VoicesDir).Order().ToList());
        Assert.False(Directory.Exists(Path.Combine(s.VoicesDir, ".libraries", LibraryUuid + ".tmp")));
    }

    [Fact]
    public async Task Library_MayNotTakeAVoiceOfAnotherKind_NorPointAtFilesOutsideIt()
    {
        await using var s = await Start(moreVoices: dir => File.WriteAllText(Path.Combine(dir, "erin.json"), """{"style": "穏やかな声"}"""));
        var wav = WavBytes();
        var before = Directory.GetFiles(s.VoicesDir).Order().ToList();
        string outside = Path.Combine(Path.GetTempPath(), $"outside-{Guid.NewGuid():N}.wav");
        File.WriteAllBytes(outside, wav);
        try
        {
            foreach (var files in new[]
            {
                new Dictionary<string, byte[]> { ["ERIN.wav"] = wav },                                           // a designed voice's name
                new Dictionary<string, byte[]> { ["carol.wav"] = wav, ["voices.json"] = "{}"u8.ToArray() },
                // A clip anywhere on the PC would be a voice, and its sample handed out.
                new Dictionary<string, byte[]> { ["carol.wav"] = wav, ["dave.json"] = Encoding.UTF8.GetBytes(new JsonObject { ["ref_wav"] = outside }.ToJsonString()) },
                new Dictionary<string, byte[]> { ["carol.wav"] = wav, ["dave.json"] = """{"ref_wav": "../alice.wav"}"""u8.ToArray() },
                new Dictionary<string, byte[]> { ["carol.wav"] = wav, ["dave.json"] = """{"prompt_wav": "alice.wav", "prompt_text": "x"}"""u8.ToArray() },
                new Dictionary<string, byte[]> { ["carol.wav"] = wav, ["dave.json"] = "[1]"u8.ToArray() },
            })
            {
                var r = await Install(s, Vvlib(files));
                Assert.Equal(HttpStatusCode.UnprocessableEntity, r.StatusCode);
            }
            Assert.Equal(before, Directory.GetFiles(s.VoicesDir).Order().ToList());
        }
        finally
        {
            File.Delete(outside);
        }

        // Its own clip, by name: a voice of the transcript and options the library brings.
        var ok = await Install(s, Vvlib(new Dictionary<string, byte[]>
        {
            ["carol.wav"] = wav,
            ["carol.txt"] = "キャロルの書き起こし"u8.ToArray(),
            ["dave.json"] = """{"ref_wav": "carol.wav", "style": "明るい声"}"""u8.ToArray(),
        }));
        Assert.Equal(HttpStatusCode.NoContent, ok.StatusCode);
        Assert.Equal(new[] { "alice", "bob", "carol", "dave" }, (await Speakers(s)).Select(x => (string)x!["name"]!));
        var installed = JsonNode.Parse(await s.Client.GetStringAsync("/installed_libraries"))!.AsObject();
        Assert.Equal(new[] { "carol", "dave" }, installed[LibraryUuid]!["speakers"]!.AsArray().Select(x => (string)x!["speaker"]!["name"]!).Order());
    }

    [Fact]
    public async Task Library_UpgradeThatFails_LeavesThePreviousVersion()
    {
        await using var s = await Start();
        var wav = WavBytes();
        var png = Convert.FromBase64String("iVBORw0KGgoAAAANSUhEUgAAAAEAAAABCAYAAAAfFcSJAAAADUlEQVR42mP8z8BQDwAEhQGAhKmMIQAAAABJRU5ErkJggg==");
        Assert.Equal(HttpStatusCode.NoContent, (await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav, ["carol.png"] = png, ["dave.wav"] = wav }))).StatusCode);
        var before = Directory.GetFiles(s.VoicesDir).Order().ToList();

        // The record cannot be written (a folder stands where it is written first): its files are put back.
        string blocker = Path.Combine(s.VoicesDir, ".libraries", LibraryUuid + ".json.tmp");
        Directory.CreateDirectory(blocker);
        var r = await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav, ["erin.wav"] = wav }, version: "1.1.0"));
        Assert.Equal(HttpStatusCode.InternalServerError, r.StatusCode);
        Assert.Equal(before, Directory.GetFiles(s.VoicesDir).Order().ToList());
        Assert.Equal(png, File.ReadAllBytes(Path.Combine(s.VoicesDir, "carol.png")));
        var installed = JsonNode.Parse(await s.Client.GetStringAsync("/installed_libraries"))!.AsObject();
        Assert.Equal("1.0.0", (string?)installed[LibraryUuid]!["version"]);
        Assert.False(Directory.Exists(Path.Combine(s.VoicesDir, ".libraries", LibraryUuid + ".tmp")));

        Directory.Delete(blocker);
        Assert.Equal(HttpStatusCode.NoContent, (await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav, ["erin.wav"] = wav }, version: "1.1.0"))).StatusCode);
        Assert.Equal(new[] { "alice", "bob", "carol", "erin" }, (await Speakers(s)).Select(x => (string)x!["name"]!));
    }

    [Fact]
    public async Task Library_UpgradeThatRenamesAFileByCase_KeepsOnlyTheNewName()
    {
        await using var s = await Start();
        var wav = WavBytes();
        Assert.Equal(HttpStatusCode.NoContent, (await Install(s, Vvlib(new Dictionary<string, byte[]> { ["carol.wav"] = wav }))).StatusCode);
        Assert.Equal(HttpStatusCode.NoContent, (await Install(s, Vvlib(new Dictionary<string, byte[]> { ["CAROL.wav"] = wav }, version: "1.1.0"))).StatusCode);
        Assert.Equal(new[] { "CAROL.wav" }, Directory.GetFiles(s.VoicesDir, "*.wav").Select(Path.GetFileName).Where(f => f!.Equals("carol.wav", StringComparison.OrdinalIgnoreCase)));

        Assert.Equal(HttpStatusCode.NoContent, (await s.Client.PostAsync($"/uninstall_library/{LibraryUuid}", null)).StatusCode);
        Assert.Equal(new[] { "alice.wav", "bob.wav" }, Directory.GetFiles(s.VoicesDir, "*.wav").Select(Path.GetFileName).Order());
    }

    [Fact]
    public async Task KatakanaEnglish_ReadsEnglishWords_UnlessTurnedOff()
    {
        string model = Path.Combine(VoxCpm.IO.HuggingFaceHub.CacheRoot, VoxCpm.Text.Kanalizer.Repo.Replace('/', Path.DirectorySeparatorChar),
            VoxCpm.Text.Kanalizer.Revision, VoxCpm.Text.Kanalizer.FileName.Replace('/', Path.DirectorySeparatorChar));
        Assert.SkipWhen(!File.Exists(model), "The kanalizer model is not in the Hugging Face cache.");
        await using var s = await TestServer.StartAsync(
            prepareVoices: dir => TestServer.WriteWav(Path.Combine(dir, "alice.wav")),
            voicevox: new VoicevoxOptions
            {
                LicenseDir = Path.Combine(AppContext.BaseDirectory, "no-such-dir"),
                Kanalizer = Task.FromResult<VoxCpm.Text.Kanalizer?>(new VoxCpm.Text.Kanalizer(model)),
            });
        int style = await StyleId(s, "alice");
        string Read(JsonNode? phrases) => VoicevoxText.FromAccentPhrases(phrases);
        Assert.Equal("今日はグーグルで検索。", Read((await AudioQuery(s, "今日はGoogleで検索。", style))["accent_phrases"]));
        var r = await s.Client.PostAsync($"/audio_query?text={Uri.EscapeDataString("今日はGoogleで検索。")}&speaker={style}&enable_katakana_english=false", null);
        Assert.Equal("今日はGoogleで検索。", Read(JsonNode.Parse(await r.Content.ReadAsStringAsync())!["accent_phrases"]));
        r = await s.Client.PostAsync($"/accent_phrases?text={Uri.EscapeDataString("Slackに投稿")}&speaker={style}", null);
        Assert.Equal("スラックに投稿", Read(JsonNode.Parse(await r.Content.ReadAsStringAsync())));
        // A sentence without kana is not Japanese: the model reads it in its own language.
        Assert.Equal("Hello, everyone.", Read((await AudioQuery(s, "Hello, everyone.", style))["accent_phrases"]));
        Assert.Equal("我用Google搜索。", Read((await AudioQuery(s, "我用Google搜索。", style))["accent_phrases"]));

        // A word of the user dictionary keeps its reading.
        await s.Client.PostAsync("/user_dict_word?surface=Google&pronunciation=ゴーグル&accent_type=1", null);
        Assert.Equal("今日はゴーグルで検索。", Read((await AudioQuery(s, "今日はGoogleで検索。", style))["accent_phrases"]));
        var manifest = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!;
        Assert.True((bool)manifest["supported_features"]!["apply_katakana_english"]!);
    }
}
