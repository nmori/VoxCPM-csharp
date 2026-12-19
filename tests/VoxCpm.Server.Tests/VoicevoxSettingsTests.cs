using System.Net;
using System.Text;
using System.Text.Json.Nodes;
using VoxCpm.Server.Voicevox;

namespace VoxCpm.Server.Tests;

/// <summary>The VOICEVOX engine's settings page (GET /setting) and how its settings reach the engine.</summary>
public class VoicevoxSettingsTests
{
    private static string TempFile() =>
        Path.Combine(Path.GetTempPath(), "voxcpm-server-tests", Guid.NewGuid().ToString("N"), "voicevox-settings.json");

    private static Task<TestServer> Start(VoicevoxSettingsStore? store = null, string? apiKey = null, bool useGpu = false,
        IReadOnlyList<string>? notes = null, Action<string>? moreVoices = null) =>
        TestServer.StartAsync(
            apiKey: apiKey,
            prepareVoices: dir =>
            {
                TestServer.WriteWav(Path.Combine(dir, "alice.wav"));
                moreVoices?.Invoke(dir);
            },
            voicevox: new VoicevoxOptions
            {
                EngineVersion = "9.8.7",
                LicenseDir = Path.Combine(AppContext.BaseDirectory, "no-such-dir"),
                Settings = store ?? new VoicevoxSettingsStore(null),
                UseGpu = useGpu,
                SupportedDevices = () => new JsonObject { ["cpu"] = true, ["cuda"] = true, ["dml"] = false },
                StartupNotes = notes ?? [],
            });

    private static async Task<JsonObject> Values(TestServer s) =>
        JsonNode.Parse(await s.Client.GetStringAsync("/setting/values"))!.AsObject();

    private static async Task<HttpResponseMessage> Post(TestServer s, string json, string? bearer = null) =>
        await s.PostJsonAsync("/setting/values", json, bearer);

    private static async Task<int> StyleId(TestServer s)
    {
        var speakers = JsonNode.Parse(await s.Client.GetStringAsync("/speakers"))!.AsArray();
        return (int)speakers[0]!["styles"]![0]!["id"]!;
    }

    private static async Task Synthesize(TestServer s, int style)
    {
        var q = await s.Client.PostAsync($"/audio_query?text={Uri.EscapeDataString("こんにちは。")}&speaker={style}", null);
        var r = await s.PostJsonAsync($"/synthesis?speaker={style}", await q.Content.ReadAsStringAsync());
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
    }

    [Fact]
    public async Task ThePageAndItsValuesAreServed()
    {
        await using var s = await Start(notes: ["note"]);
        var page = await s.Client.GetAsync("/setting");
        Assert.Equal(HttpStatusCode.OK, page.StatusCode);
        Assert.Equal("text/html", page.Content.Headers.ContentType?.MediaType);
        string html = await page.Content.ReadAsStringAsync();
        Assert.Contains("VoxCPM2 エンジンの設定", html);
        Assert.DoesNotContain("Irodori-TTS エンジン", html);

        var v = await Values(s);
        Assert.Equal("standard", (string?)v["settings"]!["quality"]);
        Assert.Equal("auto", (string?)v["settings"]!["gpu_precision"]);
        Assert.Equal("auto", (string?)v["settings"]!["gpu_quantize"]);
        Assert.False((bool)v["needs_restart"]!);
        Assert.False((bool)v["use_gpu"]!);
        Assert.True((bool)v["devices"]!["cuda"]!);
        Assert.Equal("fake", (string?)v["backend"]);
        Assert.Equal("9.8.7", (string?)v["version"]);
        Assert.Equal(s.VoicesDir, (string?)v["voices_dir"]);
        Assert.Equal("note", (string?)v["notes"]![0]);
    }

    [Fact]
    public async Task TheManifestLinksToThePageAtTheEnginesPort()
    {
        await using var s = await Start();
        var manifest = JsonNode.Parse(await s.Client.GetStringAsync("/engine_manifest"))!;
        // The test server listens on port 0 (any free port); VOICEVOX passes the port it chose with --port.
        Assert.Equal("http://127.0.0.1:0/setting", (string?)manifest["url"]);
        var terms = (string)manifest["terms_of_service"]!;
        Assert.StartsWith("> **[エンジンの設定を開く](http://127.0.0.1:0/setting)**", terms);
        Assert.Contains("利用規約", terms);  // the packaged terms follow
    }

    [Theory]
    [InlineData("127.0.0.1", 50131, "http://127.0.0.1:50131/setting")]
    [InlineData("0.0.0.0", 50132, "http://127.0.0.1:50132/setting")]
    [InlineData("localhost", 50131, "http://localhost:50131/setting")]
    [InlineData("::1", 50131, "http://[::1]:50131/setting")]
    public void TheSettingsUrlIsReachableFromThisPc(string host, int port, string expected) =>
        Assert.Equal(expected, VoicevoxApi.SettingsUrl(host, port));

    [Fact]
    public async Task TheQualityAppliesToTheNextSynthesis()
    {
        await using var s = await Start();
        int style = await StyleId(s);

        await Synthesize(s, style);
        Assert.Equal(10, s.Engine.Requests[^1].InferenceTimesteps);   // standard: VoxCPM2's default

        var r = await Post(s, """{"quality":"fast"}""");
        Assert.Equal(HttpStatusCode.OK, r.StatusCode);
        Assert.False((bool)JsonNode.Parse(await r.Content.ReadAsStringAsync())!["needs_restart"]!);
        await Synthesize(s, style);
        Assert.Equal(6, s.Engine.Requests[^1].InferenceTimesteps);

        await Post(s, """{"quality":"quality"}""");
        await Synthesize(s, style);
        Assert.Equal(16, s.Engine.Requests[^1].InferenceTimesteps);
    }

    [Fact]
    public async Task TheStandardQualityKeepsAVoicesOwnSteps()
    {
        await using var s = await Start(moreVoices: dir => File.WriteAllText(Path.Combine(dir, "alice.json"), """{"inference_timesteps": 12}"""));
        int style = await StyleId(s);
        await Synthesize(s, style);
        Assert.Equal(12, s.Engine.Requests[^1].InferenceTimesteps);
        await Post(s, """{"quality":"fast"}""");
        await Synthesize(s, style);
        Assert.Equal(6, s.Engine.Requests[^1].InferenceTimesteps);
    }

    [Fact]
    public async Task StartUpSettingsAreSavedAndAskForARestart()
    {
        string file = TempFile();
        await using (var s = await Start(new VoicevoxSettingsStore(file)))
        {
            var r = await Post(s, """{"gpu_precision":"fp32","gpu_quantize":"int8"}""");
            Assert.Equal(HttpStatusCode.OK, r.StatusCode);
            var v = JsonNode.Parse(await r.Content.ReadAsStringAsync())!;
            Assert.True((bool)v["needs_restart"]!);
            Assert.Equal("fp32", (string?)v["settings"]!["gpu_precision"]);
            Assert.Equal("auto", (string?)v["running"]!["gpu_precision"]);
            Assert.Equal("standard", (string?)v["settings"]!["quality"]);   // keys left out are kept

            // Back to what the engine runs with: no restart needed.
            await Post(s, """{"gpu_precision":"auto","gpu_quantize":"auto"}""");
            Assert.False((bool)(await Values(s))["needs_restart"]!);
            await Post(s, """{"gpu_quantize":"none"}""");
        }

        // The next start reads the file.
        var store = new VoicevoxSettingsStore(file);
        Assert.Null(store.LoadError);
        Assert.Equal("none", store.Running.GpuQuantize);
        Assert.Equal("auto", store.Running.GpuPrecision);
        Assert.False(File.Exists(file + ".tmp"));
    }

    [Theory]
    [InlineData("""{"quality":"best"}""", "quality")]
    [InlineData("""{"gpu_precision":3}""", "gpu_precision")]
    [InlineData("""{"gpu_precision":"fp16"}""", "gpu_precision")]
    [InlineData("""{"gpu_quantize":"int4"}""", "gpu_quantize")]
    public async Task UnknownValuesAreRefused(string json, string key)
    {
        await using var s = await Start();
        var r = await Post(s, json);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, r.StatusCode);
        Assert.Contains(key, await r.Content.ReadAsStringAsync());
        Assert.Equal("standard", (string?)(await Values(s))["settings"]!["quality"]);
        Assert.Equal("auto", (string?)(await Values(s))["settings"]!["gpu_quantize"]);
    }

    [Fact]
    public async Task OnlyJsonIsAccepted()
    {
        // A form (which a page of any site could send without asking first) is refused.
        await using var s = await Start();
        var r = await s.Client.PostAsync("/setting/values", new StringContent("quality=fast", Encoding.UTF8, "application/x-www-form-urlencoded"));
        Assert.Equal(HttpStatusCode.UnsupportedMediaType, r.StatusCode);
        Assert.Equal(HttpStatusCode.UnprocessableEntity, (await Post(s, "[1]")).StatusCode);
        Assert.Equal("standard", (string?)(await Values(s))["settings"]!["quality"]);
    }

    [Fact]
    public async Task APageOfAnotherSiteCannotChangeThem()
    {
        await using var s = await Start();
        var req = new HttpRequestMessage(HttpMethod.Post, "/setting/values")
        {
            Content = new StringContent("""{"quality":"fast"}""", Encoding.UTF8, "application/json"),
        };
        req.Headers.Add("Origin", "https://example.com");
        Assert.Equal(HttpStatusCode.Forbidden, (await s.Client.SendAsync(req)).StatusCode);
        Assert.Equal("standard", (string?)(await Values(s))["settings"]!["quality"]);
    }

    [Fact]
    public async Task WithAnApiKeyThePageOpensButTheValuesNeedTheKey()
    {
        await using var s = await Start(apiKey: "k");
        var page = await s.Client.GetAsync("/setting");
        Assert.Equal(HttpStatusCode.OK, page.StatusCode);
        // The page asks for the key when the values answer 401, and sends it with both reads and saves.
        string html = await page.Content.ReadAsStringAsync();
        Assert.Contains("id=\"key-box\"", html);
        Assert.Contains("headers.Authorization = `Bearer ${key}`", html);
        Assert.Equal(HttpStatusCode.Unauthorized, (await s.Client.GetAsync("/setting/values")).StatusCode);
        Assert.Equal(HttpStatusCode.Unauthorized, (await Post(s, """{"quality":"fast"}""")).StatusCode);
        Assert.Equal(HttpStatusCode.OK, (await Post(s, """{"quality":"fast"}""", bearer: "k")).StatusCode);
    }

    [Fact]
    public async Task TwoSavesAtOnceKeepEachOthersChanges()
    {
        var store = new VoicevoxSettingsStore(null);
        using var merging = new ManualResetEventSlim();
        using var release = new ManualResetEventSlim();
        var first = Task.Run(() => store.Update(current =>
        {
            merging.Set();
            release.Wait();
            return VoicevoxSettings.FromJson(JsonNode.Parse("""{"quality":"fast"}""")!.AsObject(), current);
        }));
        Assert.True(merging.Wait(TimeSpan.FromSeconds(10)));
        // A second save while the first is still merging waits for it, and merges into what it saved.
        var second = Task.Run(() => store.Update(current => VoicevoxSettings.FromJson(JsonNode.Parse("""{"song":"on"}""")!.AsObject(), current)));
        await Task.Delay(100);
        Assert.False(second.IsCompleted);
        release.Set();
        await Task.WhenAll(first, second);
        Assert.Equal("fast", store.Current.Quality);
        Assert.Equal("on", store.Current.Song);
    }

    [Theory]
    [InlineData("mora_editing")]
    [InlineData("song")]
    [InlineData("song_teacher")]
    public void TheMoraAndSongSettings_NeedARestart(string key)
    {
        var running = new VoicevoxSettings();
        string value = key == "song_teacher" ? "off" : "on";
        var next = VoicevoxSettings.FromJson(JsonNode.Parse($$"""{"{{key}}":"{{value}}"}""")!.AsObject(), running);
        Assert.True(next.NeedsRestartFrom(running));
        Assert.Throws<ArgumentException>(() => VoicevoxSettings.FromJson(JsonNode.Parse($$"""{"{{key}}":"maybe"}""")!.AsObject(), running));
    }

    [Fact]
    public void AFileThatCannotBeReadGivesTheDefaults()
    {
        string file = TempFile();
        Directory.CreateDirectory(Path.GetDirectoryName(file)!);
        File.WriteAllText(file, "{ not json");
        var store = new VoicevoxSettingsStore(file);
        Assert.Equal(new VoicevoxSettings(), store.Running);
        Assert.Contains(file, store.LoadError);

        File.WriteAllText(file, """{"quality":"loud"}""");
        Assert.NotNull(new VoicevoxSettingsStore(file).LoadError);

        File.Delete(file);
        var missing = new VoicevoxSettingsStore(file);
        Assert.Null(missing.LoadError);
        Assert.Equal(new VoicevoxSettings(), missing.Running);
    }

    // ---- start-up options ----

    [Fact]
    public void CpuModeStaysOnTheCpuAndIgnoresTheGpuSettings()
    {
        var c = VoicevoxStartup.Apply(new VoicevoxSettings { GpuPrecision = "fp32", GpuQuantize = "int8" }, useGpu: false, null, null, null);
        Assert.Equal("cpu", c.Device);
        Assert.Equal("auto", c.Precision);
        Assert.Equal("auto", c.Quantize);
        Assert.Empty(c.Notes);

        // A device given by hand (command line or environment) wins.
        Assert.Equal("cuda", VoicevoxStartup.Apply(new VoicevoxSettings(), useGpu: false, "cuda", null, null).Device);
    }

    [Fact]
    public void GpuModeUsesTheSettings()
    {
        var auto = VoicevoxStartup.Apply(new VoicevoxSettings(), useGpu: true, null, null, null);
        Assert.Equal(("auto", "auto", "auto"), (auto.Device, auto.Precision, auto.Quantize));
        Assert.Empty(auto.Notes);

        var set = VoicevoxStartup.Apply(new VoicevoxSettings { GpuPrecision = "fp32", GpuQuantize = "int8" }, useGpu: true, null, null, null);
        Assert.Equal(("auto", "fp32", "int8"), (set.Device, set.Precision, set.Quantize));
        Assert.Empty(set.Notes);
    }

    [Fact]
    public void GpuOptionsGivenByHandWin()
    {
        var c = VoicevoxStartup.Apply(new VoicevoxSettings { GpuPrecision = "fp32", GpuQuantize = "int8" }, useGpu: true, "cuda:0", "bf16", "none");
        Assert.Equal(("cuda:0", "bf16", "none"), (c.Device, c.Precision, c.Quantize));
        Assert.Equal(2, c.Notes.Count);

        // Given by hand with the setting on auto: nothing to report.
        Assert.Empty(VoicevoxStartup.Apply(new VoicevoxSettings(), useGpu: true, null, "bf16", "none").Notes);
    }
}
