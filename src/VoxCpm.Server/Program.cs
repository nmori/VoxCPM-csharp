// Derived from Irodori-TTS-csharp (MIT License, Copyright (c) 2026 Aratako). See NOTICE.
using System.Globalization;
using System.Reflection;
using System.Text.Json.Nodes;
using TorchSharp;
using VoxCpm;
using VoxCpm.Server;
using VoxCpm.Server.Voicevox;

var opts = Args.Parse(args);
if (opts.ContainsKey("help") || opts.ContainsKey("h"))
{
    Console.WriteLine(Args.Usage);
    return 0;
}
string? Env(string name) => Environment.GetEnvironmentVariable(name) is { Length: > 0 } e ? e.Trim() : null;
string? Opt(string key, string env) => Args.Str(opts, key) ?? Env(env);

// VOICEVOX (--voicevox): the VOICEVOX editor starts the engine with "--host <H> --port <P>", plus "--use_gpu" in its
// GPU mode, and reads its output as UTF-8 (VV_OUTPUT_LOG_UTF8=1).
bool voicevox = opts.ContainsKey("voicevox");
bool useGpu = opts.ContainsKey("use_gpu");
if (voicevox && Console.IsOutputRedirected) Console.OutputEncoding = new System.Text.UTF8Encoding(false);

// Started without a console (e.g. by Speech.dll): write the log to a file instead.
if (Args.Str(opts, "log-file") is string logFile)
{
    var dir = Path.GetDirectoryName(Path.GetFullPath(logFile));
    if (!string.IsNullOrEmpty(dir)) Directory.CreateDirectory(dir);
    var writer = new StreamWriter(new FileStream(logFile, FileMode.Create, FileAccess.Write, FileShare.ReadWrite)) { AutoFlush = true };
    Console.SetOut(writer);
    Console.SetError(writer);
    Console.WriteLine($"[server] started {DateTime.Now:yyyy-MM-dd HH:mm:ss} pid={Environment.ProcessId} args={string.Join(' ', args)}");
}

// Exit together with the process that launched us, so the model does not keep holding (GPU) memory.
using var parentExited = new CancellationTokenSource();
if (Args.Str(opts, "parent-pid") is string parentPidText)
{
    try
    {
        var parent = System.Diagnostics.Process.GetProcessById(int.Parse(parentPidText, CultureInfo.InvariantCulture));
        _ = Task.Run(async () =>
        {
            await parent.WaitForExitAsync();
            Console.WriteLine($"[server] parent process {parentPidText} exited; shutting down.");
            parentExited.Cancel();
        });
    }
    catch (ArgumentException)
    {
        Console.Error.WriteLine($"error: parent process {parentPidText} is not running.");
        return 1;
    }
}

// --model-device / --model-precision: the names the Irodori launcher (Speech.dll) passes. The command line comes
// before the environment (VOXCPM_DEVICE / VOXCPM_PRECISION, which PlayEngine sets from the user's choice), so a
// --device written in the launcher's serverArgs still wins. "auto" counts as not given.
static string? Given(string? value) => value is null || value.Equals("auto", StringComparison.OrdinalIgnoreCase) ? null : value;
string? deviceGiven = Given(Args.Str(opts, "device") ?? Args.Str(opts, "model-device") ?? Env("VOXCPM_DEVICE"));
string? precisionGiven = Given(Args.Str(opts, "precision") ?? Args.Str(opts, "model-precision") ?? Env("VOXCPM_PRECISION"));
string? quantizeGiven = Given(Opt("quantize", "VOXCPM_QUANTIZE"));
string device = deviceGiven ?? "auto", precision = precisionGiven ?? "auto", quantize = quantizeGiven ?? "auto";

// The engine's settings for VOICEVOX (its settings page, GET /setting): the quality applies to each synthesis, the
// rest to how the model loads, here before it loads. VOICEVOX's CPU mode keeps the model on the CPU.
VoicevoxSettingsStore? voicevoxSettings = null;
VoicevoxUserDict? voicevoxUserDict = null;
Task<VoxCpm.Text.Kanalizer?>? voicevoxKanalizer = null;
Task<VoxCpm.Audio.IPhonemeRecognizer?>? voicevoxPhonemes = null;
VoicevoxReadings? voicevoxReadings = null;
VoicevoxTeachers? voicevoxTeachers = null;
List<string> voicevoxNotes = [];
if (voicevox)
{
    voicevoxSettings = new(Path.Combine(VoicevoxDataDir(), "voicevox-settings.json"));
    if (voicevoxSettings.LoadError is string loadError) Console.WriteLine($"[voicevox] {loadError}");
    var choice = VoicevoxStartup.Apply(voicevoxSettings.Running, useGpu, deviceGiven, precisionGiven, quantizeGiven);
    (device, precision, quantize, voicevoxNotes) = (choice.Device, choice.Precision, choice.Quantize, choice.Notes);
    Console.WriteLine($"[voicevox] settings {voicevoxSettings.Running.ToJson().ToJsonString()} ({voicevoxSettings.FilePath})");
    foreach (var note in voicevoxNotes) Console.WriteLine($"[voicevox] {note}");
    voicevoxUserDict = new(Path.Combine(VoicevoxDataDir(), "voicevox-user-dict.json"));
    if (voicevoxUserDict.LoadError is string dictError) Console.WriteLine($"[voicevox] {dictError}");
    // English words → katakana (kanalizer, ~4 MB, fetched once), when the editor asks for it (its default).
    voicevoxKanalizer = Task.Run<VoxCpm.Text.Kanalizer?>(async () =>
    {
        try
        {
            string path = await VoxCpm.IO.HuggingFaceHub.DownloadAsync(VoxCpm.Text.Kanalizer.Repo, VoxCpm.Text.Kanalizer.FileName,
                VoxCpm.Text.Kanalizer.Revision);
            return new VoxCpm.Text.Kanalizer(path);
        }
        catch (Exception ex)
        {
            Console.WriteLine($"[voicevox] English words are read as written: the katakana model could not be loaded ({ex.GetBaseException().Message})");
            return null;
        }
    });
    // Editing morae (setting mora_editing) and singing (song): the phoneme recognizer (~120 MB, fetched once, run on
    // the CPU), and what the sentences read as, kept next to the settings.
    if (voicevoxSettings.Running.MoraEditingOn || voicevoxSettings.Running.SongOn)
    {
        voicevoxPhonemes = Task.Run<VoxCpm.Audio.IPhonemeRecognizer?>(async () =>
        {
            try
            {
                var recognizer = await PhonemeCtc.LoadAsync();
                Console.WriteLine("[voicevox] the phoneme recognizer is ready (mora editing / song)");
                return recognizer;
            }
            catch (Exception ex)
            {
                Console.WriteLine($"[voicevox] morae cannot be edited nor songs sung: the phoneme recognizer could not be loaded ({ex.GetBaseException().Message})");
                return null;
            }
        });
        voicevoxReadings = new(Path.Combine(VoicevoxDataDir(), "voicevox-readings.json"));
        if (voicevoxReadings.LoadError is string readingsError) Console.WriteLine($"[voicevox] {readingsError}");
    }
    // VOICEVOX ENGINE's singing teachers as this engine's (the editor's 歌い方).
    if (voicevoxSettings.Running.SongTeacherOn && VoicevoxSettings.IsLocalEngineUrl(voicevoxSettings.Running.SongTeacherUrl))
        voicevoxTeachers = new(voicevoxSettings.Running.SongTeacherUrl, Path.Combine(VoicevoxDataDir(), "voicevox-teachers.json"));
}

ServerOptions options;
try
{
    options = new ServerOptions
    {
        Host = Opt("host", "VOXCPM_HOST") ?? "127.0.0.1",
        Port = int.Parse(Opt("port", "VOXCPM_PORT") ?? (voicevox ? "50131" : "8090"), CultureInfo.InvariantCulture),
        ModelName = Opt("model-name", "VOXCPM_MODEL_NAME") ?? "voxcpm-tts",
        ApiKey = Opt("api-key", "VOXCPM_API_KEY"),
        AllowedHosts = (Opt("allowed-hosts", "VOXCPM_ALLOWED_HOSTS") ?? "").Split(',', StringSplitOptions.RemoveEmptyEntries | StringSplitOptions.TrimEntries),
        DefaultVoice = Opt("default-voice", "VOXCPM_DEFAULT_VOICE"),
        AllowNoRef = !(Opt("allow-no-ref-voice", "VOXCPM_ALLOW_NO_REF_VOICE") ?? "true").Equals("false", StringComparison.OrdinalIgnoreCase),
        VoicesDir = Opt("voices-dir", "VOXCPM_VOICES_DIR") ?? (voicevox ? VoicevoxVoicesDir() : Path.Combine(AppContext.BaseDirectory, "voices")),
        ChunkingEnabled = !(Opt("chunking", "VOXCPM_CHUNKING") ?? "true").Equals("false", StringComparison.OrdinalIgnoreCase),
        ChunkMinChars = int.Parse(Opt("chunk-min-chars", "VOXCPM_CHUNK_MIN_CHARS") ?? "80", CultureInfo.InvariantCulture),
        FirstSentenceChunkMinChars = Opt("first-sentence-chunk-min-chars", "VOXCPM_FIRST_SENTENCE_CHUNK_MIN_CHARS") is string fs
            ? int.Parse(fs, CultureInfo.InvariantCulture) : null,
        Defaults = DefaultsFrom(opts),
        Voicevox = voicevox ? new VoicevoxOptions
        {
            EngineVersion = EngineVersion(),
            SupportedDevices = SupportedDevices,
            Settings = voicevoxSettings!,
            UserDict = voicevoxUserDict!,
            Kanalizer = voicevoxKanalizer,
            Phonemes = voicevoxPhonemes,
            Readings = voicevoxReadings ?? new(null),
            Teachers = voicevoxTeachers,
            UseGpu = useGpu,
            StartupNotes = voicevoxNotes,
        } : null,
    };
}
catch (FormatException ex)
{
    Console.Error.WriteLine($"error: {ex.Message}");
    return 1;
}

// The port opens only after the model has loaded (or, with --voicevox, at once). When another server already holds
// it, exit at once with the code the launcher recognizes (it then starts again on a free port) instead of loading the
// model for nothing.
if (!PortIsFree(options.Host, options.Port))
{
    Console.Error.WriteLine($"error: port {options.Port} on {options.Host} is already in use.");
    return 3;
}

using var stopping = CancellationTokenSource.CreateLinkedTokenSource(parentExited.Token);
string? vaeDevice = Opt("vae-device", "VOXCPM_VAE_DEVICE");
string? modelPath = Opt("model-path", "VOXCPM_MODEL_PATH") ?? Args.Str(opts, "checkpoint");
string repo = Opt("hf-model-id", "VOXCPM_HF_MODEL_ID") ?? Args.Str(opts, "hf-checkpoint") ?? VoxCpmRuntime.DefaultRepo;
var loading = Task.Run(() => LoadAsync(stopping.Token));

// Without --voicevox the port opens once the model has loaded, as Speech.dll's launcher expects. With it the port
// opens first and the model loads (and on first start downloads) behind it: the VOICEVOX editor gives an engine
// about 100 s to answer GET /version and would report a failed start.
ISpeechEngine engine;
if (voicevox)
{
    engine = new PendingEngine(loading.ContinueWith(t =>
    {
        if (t.IsFaulted && !stopping.IsCancellationRequested) Console.Error.WriteLine($"error: the model could not be loaded: {t.Exception!.GetBaseException().Message}");
        return (ISpeechEngine)t.GetAwaiter().GetResult();
    }, TaskScheduler.Default), "voxcpm2", VoicevoxApi.SampleRate);
}
else
{
    try
    {
        engine = await loading;
    }
    catch (OperationCanceledException) when (stopping.IsCancellationRequested)
    {
        return 0;
    }
    catch (Exception ex) when (ex is ArgumentException or FileNotFoundException or InvalidDataException or NotSupportedException or HttpRequestException)
    {
        Console.Error.WriteLine($"error: {ex.Message}");
        return 1;
    }
    if (parentExited.IsCancellationRequested) return 0;
}

var app = ServerApp.Build(options, engine);
app.Lifetime.ApplicationStopping.Register(stopping.Cancel);
app.Lifetime.ApplicationStopping.Register(() => voicevoxReadings?.Save());
Console.WriteLine($"[server] VoxCPM2 C# server listening on http://{options.Host}:{options.Port} " +
                  $"(model='{options.ModelName}', voices='{Path.GetFullPath(options.VoicesDir)}', backend={engine.Description})");
if (voicevox) Console.WriteLine($"[voicevox] VOICEVOX ENGINE compatible API on; the model loads in the background ({(useGpu ? "GPU" : "CPU")} mode)");
// After the load, in the background so the port is open meanwhile; a request arriving then waits (synthesis is
// serialized): a warm-up synthesis on a GPU, then every voice's clips encoded once.
var background = Task.Run(async () =>
{
    VoxCpmEngine loaded;
    try
    {
        loaded = await loading;
    }
    catch (Exception)
    {
        return;   // reported above; every synthesis answers with the error
    }
    if (!opts.ContainsKey("no-warmup") && loaded.Runtime.Device.type == DeviceType.CUDA) Warmup(loaded);
    ServerApp.PrepareVoices(loaded, new VoiceStore(options.VoicesDir, options.AllowNoRef), Console.WriteLine, stopping.Token);
});
await app.RunAsync(parentExited.Token);
stopping.Cancel();
await background;
if (loading.IsCompletedSuccessfully) loading.Result.Dispose();
return 0;

// LibTorch, the checkpoint (downloaded on first use) and the model.
async Task<VoxCpmEngine> LoadAsync(CancellationToken cancellationToken)
{
    // The distributed server carries only the CPU build of LibTorch (libtorch-cpu\); on an NVIDIA PC the CUDA build
    // is downloaded once (%VOXCPM_CACHE%\runtime or %LOCALAPPDATA%\VoxCpm\runtime). Either way it has to be loaded
    // before the first TorchSharp call. Builds that keep LibTorch next to the exe are left alone.
    int lastRuntimePercent = -1;
    string? libtorch = await VoxCpm.IO.LibTorchRuntime.Prepare(
        Args.Str(opts, "cuda-runtime-dir"),
        allowDownload: !opts.ContainsKey("no-cuda-download"),
        wantCuda: !device.StartsWith("cpu", StringComparison.OrdinalIgnoreCase),
        Console.WriteLine,
        new Progress<(string File, long Downloaded, long? Total)>(p =>
        {
            if (p.Total is not long total || total <= 0) return;
            int percent = (int)(p.Downloaded * 100 / total);
            if (percent / 10 == lastRuntimePercent / 10 && percent != 100) return;
            lastRuntimePercent = percent;
            Console.WriteLine($"[download] {p.File}: {percent}% ({p.Downloaded >> 20} / {total >> 20} MB)");
        }),
        cancellationToken);
    if (libtorch is not null) Console.WriteLine($"[runtime] LibTorch: {libtorch}");

    if (Args.Str(opts, "threads") is string threads) torch.set_num_threads(int.Parse(threads, CultureInfo.InvariantCulture));
    var watch = System.Diagnostics.Stopwatch.StartNew();
    string dir = modelPath ?? "";
    if (modelPath is null)
    {
        Console.WriteLine($"[model] {repo} (cache: {VoxCpm.IO.HuggingFaceHub.CacheRoot})");
        int lastPercent = -1;
        var progress = new Progress<(string File, long Downloaded, long? Total)>(p =>
        {
            if (p.Total is not long total || total <= 0) return;
            int percent = (int)(p.Downloaded * 100 / total);
            if (percent / 10 == lastPercent / 10 && percent != 100) return;
            lastPercent = percent;
            Console.WriteLine($"[download] {p.File}: {percent}% ({p.Downloaded >> 20} / {total >> 20} MB)");
        });
        dir = await VoxCpm.IO.HuggingFaceHub.DownloadCheckpointAsync(repo, progress, cancellationToken);
    }
    cancellationToken.ThrowIfCancellationRequested();
    var tts = VoxCpmRuntime.Load(new RuntimeOptions
    {
        ModelDirectory = dir,
        Device = device,
        Precision = precision,
        VaeDevice = vaeDevice,
        Quantize = quantize,
        Log = Console.WriteLine,
    });
    Console.WriteLine($"[model] loaded in {watch.Elapsed.TotalSeconds:F1} s ({tts.Device}, {tts.DType}{(tts.Int8 ? ", int8 LM weights" : "")})");
    return new VoxCpmEngine(tts);
}

// The engine's version (GET /version): the assembly's, without the source revision.
static string EngineVersion()
{
    var v = typeof(ServerApp).Assembly.GetCustomAttribute<AssemblyInformationalVersionAttribute>()?.InformationalVersion ?? "0.0.0";
    int plus = v.IndexOf('+');
    return plus >= 0 ? v[..plus] : v;
}

// GET /supported_devices: CUDA when an NVIDIA driver is present (the GPU mode then fetches the CUDA build of LibTorch).
static JsonObject SupportedDevices() =>
    new() { ["cpu"] = true, ["cuda"] = VoxCpm.IO.LibTorchRuntime.HasNvidiaDriver, ["dml"] = false };

// Where the VOICEVOX engine keeps its voices and settings: %VOXCPM_CACHE%, else %LOCALAPPDATA%\VoxCpm (next to the
// model cache), outside the engine's folder, which VOICEVOX replaces when the engine is updated.
static string VoicevoxDataDir() =>
    Environment.GetEnvironmentVariable("VOXCPM_CACHE") is { Length: > 0 } cache ? cache
        : Path.Combine(Environment.GetFolderPath(Environment.SpecialFolder.LocalApplicationData), "VoxCpm");

// The voices of the VOICEVOX engine, created on first start with the preset voices shipped in the package.
static string VoicevoxVoicesDir()
{
    string dir = Path.Combine(VoicevoxDataDir(), "voicevox-voices");
    if (!Directory.Exists(dir))
    {
        Directory.CreateDirectory(dir);
        string bundled = Path.Combine(AppContext.BaseDirectory, "voices");
        if (Directory.Exists(bundled))
        {
            foreach (var file in Directory.GetFiles(bundled)) File.Copy(file, Path.Combine(dir, Path.GetFileName(file)), overwrite: false);
        }
    }
    return dir;
}

static void Warmup(ISpeechEngine engine)
{
    var watch = System.Diagnostics.Stopwatch.StartNew();
    try
    {
        engine.Synthesize(new EngineRequest { Text = "こんにちは。", Seed = 0, MaxLen = 8, RetryBadCase = false }, _ => { }, CancellationToken.None);
        Console.WriteLine($"[warmup] done in {watch.Elapsed.TotalSeconds:F1} s");
    }
    catch (Exception ex)
    {
        Console.WriteLine($"[warmup] skipped: {ex.Message}");
    }
}

static bool PortIsFree(string host, int port)
{
    try
    {
        var address = host.Equals("localhost", StringComparison.OrdinalIgnoreCase)
            ? System.Net.IPAddress.Loopback
            : System.Net.IPAddress.TryParse(host, out var parsed) ? parsed : System.Net.IPAddress.Any;
        var listener = new System.Net.Sockets.TcpListener(address, port) { ExclusiveAddressUse = true };
        listener.Start();
        listener.Stop();
        return true;
    }
    catch (System.Net.Sockets.SocketException)
    {
        return false;
    }
}

// Server-wide defaults of speech options: --cfg-value, --inference-timesteps, --seed, --style, --response-format.
static JsonObject? DefaultsFrom(Dictionary<string, List<string>> o)
{
    var d = new JsonObject();
    foreach (var (arg, key) in new[] { ("cfg-value", "cfg_value"), ("inference-timesteps", "inference_timesteps"), ("seed", "seed"),
                                       ("style", "style"), ("response-format", "response_format"), ("max-len", "max_len") })
    {
        if (Args.Str(o, arg) is string v) d[key] = v;
    }
    return d.Count > 0 ? d : null;
}

internal static class Args
{
    public const string Usage = """
        Usage: voxcpm-tts-server [options]

        Server:
          --host <H>                 VOXCPM_HOST, default 127.0.0.1
          --port <P>                 VOXCPM_PORT, default 8090
          --voices-dir <DIR>         VOXCPM_VOICES_DIR, default <exe>\voices
                                     name.wav (clone) / name.wav + name.txt (transcript: ultimate cloning) /
                                     name.json ({"style": ..., "seed": ..., "cfg_value": ..., "ref_wav": ...})
          --model-name <NAME>        VOXCPM_MODEL_NAME, default voxcpm-tts (the "model" of /v1/audio/speech)
          --api-key <KEY>            VOXCPM_API_KEY (Bearer token for /v1/*, and with --voicevox its API)
          --allowed-hosts <H,H>      VOXCPM_ALLOWED_HOSTS: host names the server answers besides IP addresses, localhost,
                                     --host and this PC's name ("*": any). Others get 403 (DNS rebinding)
          --default-voice <ID>       VOXCPM_DEFAULT_VOICE
          --allow-no-ref-voice <B>   default true (voice "none": zero-shot)
          --chunking <B>             default true: split long input at punctuation
          --chunk-min-chars <N>      default 80 (non-space characters per piece)
          --first-sentence-chunk-min-chars <N>
          --log-file <PATH>          Write the log to a file (for launches without a console)
          --parent-pid <PID>         Exit when that process exits
          --no-warmup                Skip the warm-up synthesis on a GPU

        VOICEVOX (see for-voicevox/README.md):
          --voicevox                 Also serve the VOICEVOX ENGINE API (/version, /speakers, /audio_query, /synthesis ...):
                                     the port opens at once and the model loads behind it; default port 50131; voices from
                                     %VOXCPM_CACHE%\voicevox-voices or %LOCALAPPDATA%\VoxCpm\voicevox-voices
          --use_gpu                  With --voicevox: VOICEVOX's GPU mode. Without it the engine stays on the CPU

        Speech defaults (a request or a voice's .json overrides them):
          --cfg-value <F>  --inference-timesteps <N>  --seed <N>  --style <TEXT>  --response-format wav|pcm|flac  --max-len <N>

        Model:
          --model-path <DIR>         Local checkpoint directory (alias --checkpoint)
          --hf-model-id <ID>         default openbmb/VoxCPM2 (alias --hf-checkpoint); cache: VOXCPM_CACHE or %LOCALAPPDATA%\VoxCpm\hf
          --device auto|cpu|cuda     (alias --model-device; VOXCPM_DEVICE)
          --precision auto|fp32|tf32|bf16   (alias --model-precision; VOXCPM_PRECISION; auto = bf16 on CUDA, fp32 on the CPU)
          --no-cuda-download         Do not download the CUDA build of LibTorch on an NVIDIA PC (use the CPU)
          --cuda-runtime-dir <DIR>   Keep / find the CUDA build of LibTorch in DIR. Default: downloaded once, when an
                                     NVIDIA driver is present, to %VOXCPM_CACHE%\runtime or else %LOCALAPPDATA%\VoxCpm\runtime
          --vae-device <D>           AudioVAE device (default: --device)
          --quantize <auto|none|int8> int8: LM weights as int8, ~1.6 GB less memory, slower; auto (default): int8 only when GPU memory is short (env VOXCPM_QUANTIZE)
          --threads <N>              CPU threads for libtorch
        """;

    public static Dictionary<string, List<string>> Parse(string[] argv)
    {
        var result = new Dictionary<string, List<string>>(StringComparer.Ordinal);
        string? current = null;
        foreach (var a in argv)
        {
            if (a.StartsWith("--", StringComparison.Ordinal))
            {
                current = a[2..];
                int eq = current.IndexOf('=');
                if (eq >= 0)
                {
                    result[current[..eq]] = new List<string> { current[(eq + 1)..] };
                    current = null;
                    continue;
                }
                result[current] = new List<string>();
            }
            else if (current is not null)
            {
                result[current].Add(a);
            }
        }
        return result;
    }

    /// <summary>The value of <c>--key</c>; "auto" counts as unset for the engine options.</summary>
    public static string? Str(Dictionary<string, List<string>> o, string key) =>
        o.TryGetValue(key, out var v) && v.Count > 0 ? v[0] : null;
}
