// Derived from Irodori-TTS-csharp (MIT License, Copyright (c) 2026 Aratako). See NOTICE.
using System.Globalization;
using System.IO.Compression;
using System.Text.Json.Nodes;
using System.Text.RegularExpressions;
using VoxCpm.Audio;

namespace VoxCpm.Server.Voicevox;

/// <summary>Settings of the VOICEVOX-compatible API (<c>--voicevox</c>).</summary>
public sealed class VoicevoxOptions
{
    /// <summary>GET /version.</summary>
    public string EngineVersion { get; init; } = "0.0.0";

    /// <summary>Folder of the license texts listed in /engine_manifest's dependency_licenses.</summary>
    public string LicenseDir { get; init; } = Path.Combine(AppContext.BaseDirectory, "license");

    /// <summary>GET /supported_devices (<c>cpu</c>, <c>cuda</c>, <c>dml</c>).</summary>
    public Func<JsonObject> SupportedDevices { get; init; } = () => new JsonObject { ["cpu"] = true, ["cuda"] = false, ["dml"] = false };

    /// <summary>The engine's settings (GET /setting; kept in memory only unless a file is given).</summary>
    public VoicevoxSettingsStore Settings { get; init; } = new(null);

    /// <summary>Started in VOICEVOX's GPU mode (--use_gpu).</summary>
    public bool UseGpu { get; init; }

    /// <summary>Start-up settings that could not be followed (see <see cref="VoicevoxStartup.Apply"/>).</summary>
    public IReadOnlyList<string> StartupNotes { get; init; } = [];
}

/// <summary>
/// The part of the VOICEVOX ENGINE HTTP API that the VOICEVOX editor uses for talk (no singing, morphing, user
/// dictionary or library management), on top of the same engine and voices folder as /v1/audio/speech:
/// <list type="bullet">
/// <item>each voice of the voices folder with reference audio is a speaker with one style;</item>
/// <item>/audio_query carries the sentence in its accent phrases (see <see cref="VoicevoxText"/>);</item>
/// <item>/synthesis reads it back, synthesizes it and applies volumeScale, the leading and trailing silence,
///   outputSamplingRate and outputStereo (speed, pitch, intonation and per-mora edits are not supported, and the
///   manifest says so, so the editor greys them out).</item>
/// </list>
/// </summary>
internal static class VoicevoxApi
{
    /// <summary>VoxCPM2's output rate, also the manifest's default_sampling_rate.</summary>
    public const int SampleRate = 48000;

    /// <summary>
    /// The editor (an Electron page, origin app://.) and browser tools on this PC call the engine across origins.
    /// Allowed as VOICEVOX ENGINE's default policy does: app://. and http(s)://localhost / 127.0.0.1 on any port.
    /// </summary>
    private static readonly Regex AllowedOrigin = new(@"^(app://\.|https?://(localhost|127\.0\.0\.1)(:\d+)?)$", RegexOptions.IgnoreCase);

    /// <summary>Whether a page of <paramref name="origin"/> may call the engine (the editor, or a page on this PC).</summary>
    public static bool IsAllowedOrigin(string origin) => AllowedOrigin.IsMatch(origin);

    /// <summary>Longest silence before or after the speech (prePhonemeLength / postPhonemeLength), in seconds.</summary>
    public const double MaxSilenceSeconds = 30;

    /// <summary>
    /// outputSamplingRate values accepted: the common rates (the editor offers 24000 / 44100 / 48000 / 88200 / 96000).
    /// Any other rate is refused: resampling between unrelated rates needs a huge kernel (see AudioDsp.MaxKernelElements).
    /// </summary>
    public static readonly int[] OutputSampleRates = [8000, 11025, 16000, 22050, 24000, 32000, 44100, 48000, 88200, 96000, 176400, 192000];

    /// <summary>Most AudioQuery in one /multi_synthesis request.</summary>
    public const int MaxMultiSynthesis = 100;

    public static void UseCors(WebApplication app) => app.Use(async (ctx, next) =>
    {
        string origin = ctx.Request.Headers.Origin.ToString();
        if (origin.Length > 0 && AllowedOrigin.IsMatch(origin))
        {
            var h = ctx.Response.Headers;
            h.AccessControlAllowOrigin = origin;
            h.AccessControlAllowCredentials = "true";
            h.Vary = "Origin";
            if (HttpMethods.IsOptions(ctx.Request.Method) && ctx.Request.Headers.AccessControlRequestMethod.Count > 0)
            {
                h.AccessControlAllowMethods = "GET, POST, PUT, DELETE, OPTIONS";
                h.AccessControlAllowHeaders = ctx.Request.Headers.AccessControlRequestHeaders.ToString() is { Length: > 0 } asked ? asked : "*";
                h.AccessControlMaxAge = "600";
                ctx.Response.StatusCode = StatusCodes.Status200OK;
                return;
            }
        }
        await next(ctx);
    });

    public static void Map(WebApplication app, ServerOptions o, VoicevoxOptions vv, VoiceStore voices, ISpeechEngine engine)
    {
        static IResult Detail(int status, string message) => Results.Json(new JsonObject { ["detail"] = message }, statusCode: status);

        List<VoicevoxSpeaker> Speakers() => VoicevoxCatalog.Build(voices.List(out _));

        VoicevoxStyle? FindStyle(int id) => Speakers().SelectMany(s => s.Styles).FirstOrDefault(s => s.Id == id);

        // "speaker" is the style id (the older name kept by VOICEVOX ENGINE); "style_id" is accepted too.
        static int? StyleIdOf(HttpRequest r) =>
            int.TryParse(r.Query["speaker"].ToString() is { Length: > 0 } s ? s : r.Query["style_id"].ToString(),
                NumberStyles.Integer, CultureInfo.InvariantCulture, out int id) ? id : null;

        // The editor links to the engine's URL (multi-engine dialog) and shows the terms (help menu), and opens their
        // links in the browser: both lead to the settings page, at the port VOICEVOX started the engine on.
        string settingsUrl = SettingsUrl(o.Host, o.Port);
        var manifest = new Lazy<JsonObject>(() => VoicevoxManifest.Build(vv.LicenseDir, settingsUrl));

        MapSettings(app, vv, voices, engine, o.Log);

        app.MapGet("/version", () => Results.Json(vv.EngineVersion));
        app.MapGet("/core_versions", () => Results.Json(new JsonArray(vv.EngineVersion)));
        app.MapGet("/engine_manifest", () => Results.Json(manifest.Value));
        app.MapGet("/supported_devices", () => Results.Json(vv.SupportedDevices()));

        app.MapGet("/speakers", () => Results.Json(new JsonArray(Speakers().Select(s => (JsonNode)new JsonObject
        {
            ["name"] = s.Name,
            ["speaker_uuid"] = s.Uuid,
            ["styles"] = new JsonArray(s.Styles.Select(st => (JsonNode)new JsonObject
            {
                ["name"] = st.Name,
                ["id"] = st.Id,
                ["type"] = "talk",
            }).ToArray()),
            ["version"] = vv.EngineVersion,
            ["supported_features"] = new JsonObject { ["permitted_synthesis_morphing"] = "NOTHING" },
        }).ToArray())));

        app.MapGet("/speaker_info", (HttpRequest r) =>
        {
            string uuid = r.Query["speaker_uuid"].ToString();
            var speaker = Speakers().FirstOrDefault(s => s.Uuid.Equals(uuid, StringComparison.OrdinalIgnoreCase));
            if (speaker is null) return Detail(404, $"該当する話者が見つかりません: {uuid}");
            string picture = Convert.ToBase64String(Picture(voices.DirectoryPath, speaker.Voice));
            var samples = new JsonArray(VoiceSamples(speaker.Voice).Select(x => (JsonNode)x).ToArray());
            return Results.Json(new JsonObject
            {
                ["policy"] = Policy(speaker.Voice),
                ["portrait"] = picture,
                ["style_infos"] = new JsonArray(speaker.Styles.Select(st => (JsonNode)new JsonObject
                {
                    ["id"] = st.Id,
                    ["icon"] = picture,
                    ["portrait"] = null,
                    ["voice_samples"] = samples.DeepClone(),
                }).ToArray()),
            });
        });

        // Singing is not supported (manifest: sing = false); an empty list keeps clients that ask anyway working.
        app.MapGet("/singers", () => Results.Json(new JsonArray()));

        // The model loads (and on first start downloads) behind the open port: initializing a style waits for it.
        app.MapPost("/initialize_speaker", async (HttpRequest r) =>
        {
            if (StyleIdOf(r) is not int id || FindStyle(id) is null) return Detail(404, "該当するスタイルが見つかりません。");
            try
            {
                if (engine is PendingEngine pending) await pending.Loading;
            }
            catch (Exception ex)
            {
                return Detail(500, $"モデルを読み込めませんでした: {ex.GetBaseException().Message}");
            }
            return Results.NoContent();
        });

        app.MapGet("/is_initialized_speaker", (HttpRequest r) =>
        {
            if (StyleIdOf(r) is not int id || FindStyle(id) is null) return Detail(404, "該当するスタイルが見つかりません。");
            return Results.Json(engine is not PendingEngine pending || pending.IsReady);
        });

        app.MapPost("/audio_query", (HttpRequest r) =>
        {
            if (StyleIdOf(r) is not int id || FindStyle(id) is null) return Detail(404, "該当するスタイルが見つかりません。");
            var phrases = VoicevoxText.ToAccentPhrases(r.Query["text"].ToString());
            return Results.Json(new JsonObject
            {
                ["accent_phrases"] = phrases,
                ["speedScale"] = 1.0,
                ["pitchScale"] = 0.0,
                ["intonationScale"] = 1.0,
                ["volumeScale"] = 1.0,
                ["prePhonemeLength"] = 0.1,
                ["postPhonemeLength"] = 0.1,
                ["pauseLength"] = null,
                ["pauseLengthScale"] = 1.0,
                ["outputSamplingRate"] = SampleRate,
                ["outputStereo"] = false,
                ["kana"] = VoicevoxText.Kana(phrases),
            });
        });

        app.MapPost("/accent_phrases", (HttpRequest r) =>
        {
            if (StyleIdOf(r) is not int id || FindStyle(id) is null) return Detail(404, "該当するスタイルが見つかりません。");
            bool isKana = r.Query["is_kana"].ToString().Equals("true", StringComparison.OrdinalIgnoreCase);
            return Results.Json(VoicevoxText.ToAccentPhrases(r.Query["text"].ToString(), isKana));
        });

        // Pitch and lengths are the model's own: the phrases go back unchanged.
        async Task<IResult> Echo(HttpRequest r) =>
            await JsonNode.ParseAsync(r.Body) is JsonArray phrases ? Results.Json(phrases) : Detail(422, "アクセント句のリストを送ってください。");
        app.MapPost("/mora_data", (Delegate)Echo);
        app.MapPost("/mora_length", (Delegate)Echo);
        app.MapPost("/mora_pitch", (Delegate)Echo);

        app.MapPost("/validate_kana", () => Results.Json(true));

        app.MapPost("/synthesis", (Delegate)Synthesis);
        app.MapPost("/cancellable_synthesis", (Delegate)Synthesis);

        app.MapPost("/multi_synthesis", async (HttpContext ctx) =>
        {
            if (StyleIdOf(ctx.Request) is not int id || FindStyle(id) is not { } style) return Detail(404, "該当するスタイルが見つかりません。");
            if (await JsonNode.ParseAsync(ctx.Request.Body) is not JsonArray queries) return Detail(422, "AudioQuery のリストを送ってください。");
            if (queries.Count > MaxMultiSynthesis) return Detail(422, $"一度に合成できる AudioQuery は {MaxMultiSynthesis} 個までです。");
            using var zip = new MemoryStream();
            using (var archive = new ZipArchive(zip, ZipArchiveMode.Create, leaveOpen: true))
            {
                for (int i = 0; i < queries.Count; i++)
                {
                    if (queries[i] is not JsonObject query) return Detail(422, "AudioQuery のリストを送ってください。");
                    var (wav, error) = await Render(ctx, style, query);
                    if (error is not null) return error;
                    var entry = archive.CreateEntry($"{i + 1:D3}.wav", CompressionLevel.Fastest);
                    await using var s = entry.Open();
                    await s.WriteAsync(wav);
                }
            }
            return Results.File(zip.ToArray(), "application/zip");
        });

        app.MapPost("/connect_waves", async (HttpRequest r) =>
        {
            if (await JsonNode.ParseAsync(r.Body) is not JsonArray waves || waves.Count == 0) return Detail(422, "WAV (base64) のリストを送ってください。");
            AudioData? first = null;
            var channels = new List<List<float>>();
            foreach (var node in waves)
            {
                AudioData audio;
                try
                {
                    audio = WavFile.Read(new MemoryStream(Convert.FromBase64String(node!.GetValue<string>())));
                }
                catch (Exception ex) when (ex is FormatException or InvalidDataException or InvalidOperationException or EndOfStreamException or NotSupportedException)
                {
                    return Detail(422, $"WAV を読めませんでした: {ex.Message}");
                }
                first ??= audio;
                if (channels.Count == 0) channels.AddRange(Enumerable.Range(0, first.Channels).Select(_ => new List<float>()));
                for (int c = 0; c < first.Channels; c++)
                {
                    var samples = audio.Samples[Math.Min(c, audio.Channels - 1)];
                    try
                    {
                        channels[c].AddRange(audio.SampleRate == first.SampleRate ? samples : AudioDsp.Resample(samples, audio.SampleRate, first.SampleRate));
                    }
                    catch (ArgumentException ex)
                    {
                        return Detail(422, ex.Message);   // e.g. two unrelated sample rates (AudioDsp.MaxKernelElements)
                    }
                }
            }
            return Results.File(Wav(channels.Select(c => c.ToArray()).ToArray(), first!.SampleRate), "audio/wav");
        });

        // Features VOICEVOX ENGINE has and this engine does not (manifest: off): answers that keep clients going.
        app.MapGet("/presets", () => Results.Json(new JsonArray()));
        app.MapGet("/user_dict", () => Results.Json(new JsonObject()));
        app.MapPost("/import_user_dict", () => Results.NoContent());
        app.MapPost("/morphable_targets", async (HttpRequest r) =>
        {
            if (await JsonNode.ParseAsync(r.Body) is not JsonArray ids) return Detail(422, "スタイル ID のリストを送ってください。");
            var all = Speakers().SelectMany(s => s.Styles).Select(s => s.Id).ToList();
            return Results.Json(new JsonArray(ids.Select(_ =>
            {
                var targets = new JsonObject();
                foreach (var target in all) targets[target.ToString(CultureInfo.InvariantCulture)] = new JsonObject { ["is_morphable"] = false };
                return (JsonNode)targets;
            }).ToArray()));
        });

        async Task<IResult> Synthesis(HttpContext ctx)
        {
            if (StyleIdOf(ctx.Request) is not int id || FindStyle(id) is not { } style) return Detail(404, "該当するスタイルが見つかりません。");
            JsonObject? query;
            try
            {
                query = await JsonNode.ParseAsync(ctx.Request.Body) as JsonObject;
            }
            catch (System.Text.Json.JsonException)
            {
                query = null;
            }
            if (query is null) return Detail(422, "AudioQuery を JSON で送ってください。");
            var (wav, error) = await Render(ctx, style, query);
            return error ?? Results.File(wav, "audio/wav");
        }

        // Synthesize the sentence of an AudioQuery in a style and apply the query's output settings.
        async Task<(byte[] Wav, IResult? Error)> Render(HttpContext ctx, VoicevoxStyle style, JsonObject query)
        {
            static double Num(JsonNode? node, double fallback) =>
                node is JsonValue v && v.TryGetValue<double>(out var d) ? d : fallback;

            string text = VoicevoxText.FromAccentPhrases(query["accent_phrases"]);
            if (text.Length > ServerApp.MaxInputChars) return ([], Detail(422, $"文章は {ServerApp.MaxInputChars} 文字までです（{text.Length} 文字）。"));
            double volume = Num(query["volumeScale"], 1.0);
            double pre = Num(query["prePhonemeLength"], 0.1);
            double post = Num(query["postPhonemeLength"], 0.1);
            double rateValue = Num(query["outputSamplingRate"], SampleRate);
            if (!double.IsFinite(volume) || volume < 0) return ([], Detail(422, "volumeScale には 0 以上の数を指定してください。"));
            // Checked before anything is allocated: the silence is part of the answer, so an unbounded length would let
            // one request take all of the memory.
            if (!double.IsFinite(pre) || !double.IsFinite(post) || pre is < 0 or > MaxSilenceSeconds || post is < 0 or > MaxSilenceSeconds)
                return ([], Detail(422, $"prePhonemeLength と postPhonemeLength は 0〜{MaxSilenceSeconds} 秒で指定してください。"));
            if (!double.IsFinite(rateValue) || rateValue != Math.Floor(rateValue) || !OutputSampleRates.Contains((int)Math.Clamp(rateValue, 0, int.MaxValue)))
                return ([], Detail(422, $"outputSamplingRate {rateValue.ToString(CultureInfo.InvariantCulture)} には対応していません（{string.Join(" / ", OutputSampleRates)} Hz）。"));
            int outputRate = (int)rateValue;
            bool stereo = query["outputStereo"] is JsonValue sv && sv.TryGetValue<bool>(out var b) && b;

            var audio = new List<float>();
            int rate = SampleRate;
            int? steps = null;
            var sw = System.Diagnostics.Stopwatch.StartNew();
            if (text.Length > 0)
            {
                // Reported once at start-up (no stack trace again for every sentence).
                if (engine is PendingEngine { Error: string loadError }) return ([], Detail(500, $"モデルを読み込めませんでした: {loadError}"));
                EngineRequest req;
                try
                {
                    // The voice's own options (its .json: style, cfg_value, ...) and the server defaults, as for
                    // /v1/audio/speech; the quality of the settings page replaces the number of steps.
                    req = new SpeechOptions(new JsonObject(), style.Voice.Options, o.Defaults).Build(text, style.Voice, voices);
                    if (vv.Settings.Current.Timesteps() is int t) req = req with { InferenceTimesteps = t };
                    steps = req.InferenceTimesteps;
                }
                catch (SpeechOptionException ex)
                {
                    return ([], Detail(422, ex.Message));
                }
                // A seed of the voice or the server stays; otherwise one from the text and the style.
                req = req with { Seed = req.Seed ?? VoicevoxCatalog.StableSeed(text, style.Id) };
                var pieces = o.ChunkingEnabled && text.Length > o.ChunkMinChars
                    ? SpeechChunker.Split(text, o.ChunkMinChars, o.FirstSentenceChunkMinChars)
                    : [text];
                var aborted = ctx.RequestAborted;
                try
                {
                    foreach (var piece in pieces)
                    {
                        var result = await Task.Run(() => engine.Synthesize(req with { Text = piece }, null, aborted));
                        audio.AddRange(result.Audio);
                        rate = result.SampleRate;
                    }
                }
                catch (OperationCanceledException) when (aborted.IsCancellationRequested)
                {
                    return ([], Results.Empty);
                }
                catch (Exception ex) when (ex is ArgumentException or FileNotFoundException or InvalidDataException or NotSupportedException)
                {
                    return ([], Detail(422, ex.Message));
                }
                catch (Exception ex)
                {
                    o.Log($"[voicevox] synthesis failed: {ex}");
                    return ([], Detail(500, ex.GetBaseException().Message));
                }
            }

            var mono = new float[(int)Math.Round(pre * rate) + audio.Count + (int)Math.Round(post * rate)];
            int at = (int)Math.Round(pre * rate);
            for (int i = 0; i < audio.Count; i++) mono[at + i] = (float)(audio[i] * volume);
            if (outputRate != rate)
            {
                try
                {
                    mono = AudioDsp.Resample(mono, rate, outputRate);
                }
                catch (ArgumentException ex)
                {
                    return ([], Detail(422, ex.Message));
                }
            }
            o.Log($"[voicevox] style={style.Id} ({style.Voice.Id}) chars={text.Length} " +
                  $"steps={steps?.ToString(CultureInfo.InvariantCulture) ?? "-"} audio={audio.Count / (double)rate:F2}s took={sw.Elapsed.TotalSeconds:F2}s");
            return (Wav(stereo ? [mono, mono] : [mono], outputRate), null);
        }
    }

    /// <summary>The settings page's address as the editor's browser reaches it (a wildcard host is this PC).</summary>
    internal static string SettingsUrl(string host, int port)
    {
        string h = host is "0.0.0.0" or "::" or "*" or "+" or "" ? "127.0.0.1" : host.Contains(':') ? $"[{host}]" : host;
        return $"http://{h}:{port.ToString(CultureInfo.InvariantCulture)}/setting";
    }

    private static readonly Lazy<string> SettingsHtml = new(() =>
    {
        using var stream = typeof(VoicevoxApi).Assembly.GetManifestResourceStream("voicevox/setting.html")
            ?? throw new InvalidOperationException("voicevox/setting.html is not embedded.");
        using var reader = new StreamReader(stream);
        return reader.ReadToEnd();
    });

    /// <summary>
    /// GET /setting: the settings page. GET /setting/values: the settings and the engine's state. POST
    /// /setting/values (JSON only, so a page of another site cannot send it as a form): change and save them.
    /// </summary>
    private static void MapSettings(WebApplication app, VoicevoxOptions vv, VoiceStore voices, ISpeechEngine engine, Action<string> log)
    {
        JsonObject State()
        {
            var store = vv.Settings;
            var current = store.Current;
            var notes = new JsonArray();
            foreach (var note in vv.StartupNotes) notes.Add(note);
            return new JsonObject
            {
                ["settings"] = current.ToJson(),
                ["running"] = store.Running.ToJson(),
                ["needs_restart"] = current.NeedsRestartFrom(store.Running),
                ["use_gpu"] = vv.UseGpu,
                ["devices"] = vv.SupportedDevices(),
                ["backend"] = engine switch
                {
                    PendingEngine { IsReady: false } pending => pending.Error is string error ? $"読み込みに失敗しました: {error}" : "読み込み中",
                    var e => e.Description,
                },
                ["voices_dir"] = voices.DirectoryPath,
                ["settings_file"] = store.FilePath,
                ["load_error"] = store.LoadError,
                ["notes"] = notes,
                ["version"] = vv.EngineVersion,
            };
        }

        app.MapGet("/setting", () => Results.Content(SettingsHtml.Value, "text/html; charset=utf-8"));
        app.MapGet("/setting/values", () => Results.Json(State()));
        app.MapPost("/setting/values", async (HttpRequest r) =>
        {
            static IResult Fail(int status, string message) => Results.Json(new JsonObject { ["detail"] = message }, statusCode: status);
            if (!r.HasJsonContentType()) return Fail(415, "設定は JSON（Content-Type: application/json）で送ってください。");
            JsonObject? body;
            try
            {
                body = await JsonNode.ParseAsync(r.Body) as JsonObject;
            }
            catch (System.Text.Json.JsonException)
            {
                body = null;
            }
            if (body is null) return Fail(422, "設定を JSON のオブジェクトで送ってください。");
            VoicevoxSettings next;
            try
            {
                next = VoicevoxSettings.FromJson(body, vv.Settings.Current);
            }
            catch (ArgumentException ex)
            {
                return Fail(422, ex.Message);
            }
            try
            {
                vv.Settings.Save(next);
            }
            catch (Exception ex) when (ex is IOException or UnauthorizedAccessException)
            {
                return Fail(500, $"設定を保存できませんでした: {ex.Message}");
            }
            log($"[voicevox] settings saved: {next.ToJson().ToJsonString()}");
            return Results.Json(State());
        });
    }

    private static byte[] Wav(float[][] channels, int sampleRate)
    {
        using var m = new MemoryStream();
        WavFile.WritePcm16(m, channels, sampleRate);
        return m.ToArray();
    }

    /// <summary>The voice's picture: voices/&lt;id&gt;.png when there is one, else a generated icon.</summary>
    internal static byte[] Picture(string voicesDir, VoiceSpec voice)
    {
        var custom = Path.Combine(voicesDir, voice.Id + ".png");
        if (File.Exists(custom))
        {
            try
            {
                return File.ReadAllBytes(custom);
            }
            catch (IOException)
            {
            }
        }
        return PngImage.VoiceIcon((uint)VoicevoxCatalog.StableId(voice.Id) * 2654435761u);
    }

    /// <summary>The voice's reference clip as the sample to listen to (when it is a WAV of at most 3 MB).</summary>
    private static IEnumerable<string> VoiceSamples(VoiceSpec voice)
    {
        var wav = voice.RefWav ?? voice.PromptWav;
        if (wav is null || !File.Exists(wav) || new FileInfo(wav).Length > 3 * 1024 * 1024) yield break;
        byte[] bytes;
        try
        {
            bytes = File.ReadAllBytes(wav);
        }
        catch (IOException)
        {
            yield break;
        }
        yield return Convert.ToBase64String(bytes);
    }

    private static string Policy(VoiceSpec voice)
    {
        string source = string.Join("、", voice.Files.Select(Path.GetFileName));
        string how = voice.PromptText is not null ? "参照音声とその読み上げ文から、声と話し方を続けるように" : "参照音声の声を真似て";
        return $"""
            # {voice.Id}

            VoxCPM2（OpenBMB、Apache License 2.0）が、声フォルダの参照音声（{source}）をもとに、{how}読み上げます。
            この話者は、VoxCPM-csharp の VOICEVOX 互換エンジンが声フォルダのファイルから作ったもので、
            VOICEVOX の公式キャラクターではありません。

            ## 利用上の注意

            - 参照音声の声の権利は、その声の持ち主にあります。本人の許可なく他人の声を参照音声に使わないでください。
            - 生成した音声を、本人へのなりすまし、詐欺、誤解を招く目的に使わないでください。
            - 合成音声であることを、必要に応じて明示してください。
            - 配布物に入っている声（男声1〜4、女声1〜4、子供1〜4、英語・韓国語・タイ語・ベトナム語の声）は、
              VoxCPM2 の声の設計（参照音声なし、声の説明文から生成）で作った声で、実在の人物の声ではありません。

            モデルの利用条件は、openbmb/VoxCPM2 のモデルカードに従います。
            """;
    }
}
