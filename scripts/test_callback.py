import asyncio
import sys
sys.path.insert(0, "D:/speech-translation")
from client.capture.system_audio import SystemAudioCapture

async def test():
    capture = SystemAudioCapture()
    count = 0
    async for chunk in capture.stream():
        import numpy as np
        data = np.frombuffer(chunk, dtype=np.int16)
        rms = float(np.sqrt(np.mean(data.astype(float) ** 2)))
        count += 1
        with open("D:/speech-translation/debug_capture.txt", "a") as f:
            f.write(f"Chunk {count}: {len(chunk)} bytes, RMS={rms:.6f}\n")
        if count >= 20:
            break

asyncio.run(test())
