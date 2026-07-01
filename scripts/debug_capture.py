import pyaudiowpatch as pyaudio
import numpy as np

p = pyaudio.PyAudio()
wasapi_info = None
for i in range(p.get_host_api_count()):
    info = p.get_host_api_info_by_index(i)
    if "WASAPI" in info["name"]:
        wasapi_info = info
        break

loopback_device = None
for i in range(p.get_device_count()):
    dev = p.get_device_info_by_index(i)
    if dev["hostApi"] == wasapi_info["index"] and dev["isLoopbackDevice"]:
        loopback_device = dev
        break

rate = int(loopback_device["defaultSampleRate"])
chunk_size = 4800

stream = p.open(
    format=pyaudio.paFloat32,
    channels=1,
    rate=rate,
    input=True,
    input_device_index=loopback_device["index"],
    frames_per_buffer=chunk_size,
)

results = []
for i in range(3):
    raw = np.frombuffer(stream.read(chunk_size, exception_on_overflow=False), dtype=np.float32)
    rms = np.sqrt(np.mean(raw ** 2))
    results.append(f"Chunk {i+1}: RMS={rms:.6f}")

stream.stop_stream()
stream.close()
p.terminate()

with open("D:/speech-translation/debug_output.txt", "w") as f:
    f.write("\n".join(results))
