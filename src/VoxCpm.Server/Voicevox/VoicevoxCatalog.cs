// Derived from Irodori-TTS-csharp (MIT License, Copyright (c) 2026 Aratako). See NOTICE.
using System.Security.Cryptography;
using System.Text;

namespace VoxCpm.Server.Voicevox;

/// <summary>A VOICEVOX style: one voice of the voices folder.</summary>
internal sealed record VoicevoxStyle(int Id, string Name, VoiceSpec Voice);

/// <summary>A VOICEVOX speaker (character): one voice of the voices folder.</summary>
internal sealed record VoicevoxSpeaker(string Uuid, string Name, VoiceSpec Voice, IReadOnlyList<VoicevoxStyle> Styles);

/// <summary>
/// Maps the voices folder onto VOICEVOX speakers and styles. Ids are derived from the voice names, so they stay the
/// same across restarts (VOICEVOX keeps style ids in projects and presets).
/// </summary>
internal static class VoicevoxCatalog
{
    /// <summary>The one style of every speaker (VoxCPM2 is a single model; a voice's options are its own).</summary>
    public const string StyleName = "ノーマル";

    /// <summary>
    /// Speakers for <paramref name="voices"/>: every voice with reference audio. Voices without it (the zero-shot
    /// voice "none" and designed voices, a style description only) speak with a new voice each time, which does not
    /// fit a character list.
    /// </summary>
    public static List<VoicevoxSpeaker> Build(IEnumerable<VoiceSpec> voices)
    {
        var used = new HashSet<int>();
        var speakers = new List<VoicevoxSpeaker>();
        foreach (var voice in voices.Where(v => !v.NoRef).OrderBy(v => v.Id, StringComparer.Ordinal))
        {
            int id = StableId(voice.Id + "\0" + StyleName);
            while (!used.Add(id)) id = (id + 1) & 0x3FFFFFFF;
            speakers.Add(new VoicevoxSpeaker(SpeakerUuid(voice.Id), voice.Id, voice, [new VoicevoxStyle(id, StyleName, voice)]));
        }
        return speakers;
    }

    /// <summary>A positive 30-bit id from FNV-1a (small enough for every VOICEVOX client).</summary>
    public static int StableId(string key)
    {
        uint hash = 2166136261;
        foreach (byte b in Encoding.UTF8.GetBytes(key))
        {
            hash ^= b;
            hash *= 16777619;
        }
        return (int)(hash & 0x3FFFFFFF);
    }

    /// <summary>
    /// A name-based UUID (version 5 layout) for a voice id, in this engine's own namespace: a voice of the same name
    /// in another engine is another character to VOICEVOX.
    /// </summary>
    public static string SpeakerUuid(string voiceId)
    {
        var hash = SHA1.HashData(Encoding.UTF8.GetBytes("voxcpm-csharp/voicevox/speaker/" + voiceId));
        hash[6] = (byte)((hash[6] & 0x0F) | 0x50);
        hash[8] = (byte)((hash[8] & 0x3F) | 0x80);
        var hex = Convert.ToHexString(hash, 0, 16).ToLowerInvariant();
        return $"{hex[..8]}-{hex[8..12]}-{hex[12..16]}-{hex[16..20]}-{hex[20..32]}";
    }

    /// <summary>
    /// The seed for a sentence in a style: synthesis is random, and VOICEVOX expects the same query to give the same
    /// audio (it caches it and plays it again), so the seed comes from the text and the style.
    /// </summary>
    public static long StableSeed(string text, int styleId)
    {
        ulong hash = 14695981039346656037;
        foreach (byte b in Encoding.UTF8.GetBytes($"{styleId}\0{text}"))
        {
            hash ^= b;
            hash *= 1099511628211;
        }
        return (long)(hash & 0x7FFFFFFF);
    }
}
