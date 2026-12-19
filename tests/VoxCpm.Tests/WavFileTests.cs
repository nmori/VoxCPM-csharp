// Derived from Irodori-TTS-csharp (MIT License, Copyright (c) 2026 Aratako). See NOTICE.
using VoxCpm.Audio;

namespace VoxCpm.Tests;

public class WavFileTests
{
    [Theory]
    [InlineData(1, 0)]     // no sample size: would divide by zero
    [InlineData(1, 4)]     // under a byte: likewise
    [InlineData(1, 12)]
    [InlineData(2, 4)]     // ADPCM
    public void WavReadRefusesAnUnsupportedSampleFormatBeforeDecoding(int format, int bits)
    {
        using var ms = new MemoryStream();
        WavFile.WritePcm16(ms, [new float[100]], 24000);
        var bytes = ms.ToArray();
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(20), (ushort)format);
        System.Buffers.Binary.BinaryPrimitives.WriteUInt16LittleEndian(bytes.AsSpan(34), (ushort)bits);
        Assert.Throws<NotSupportedException>(() => WavFile.Read(new MemoryStream(bytes)));
    }
}
