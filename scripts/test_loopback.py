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

print(f"Loopback: {loopback_device['name']}")
print(f"Sample rate: {loopback_device['defaultSampleRate']}")

stream = p.open(
    format=pyaudio.paFloat32,
    channels=1,
    rate=int(loopback_device["defaultSampleRate"]),
    input=True,
    input_device_index=loopback_device["index"],
    frames_per_buffer=4800,
)

print("Recording 3s... Play YouTube now!")
raw = np.frombuffer(stream.read(48000 * 3), dtype=np.float32)
rms = np.sqrt(np.mean(raw ** 2))
peak = np.max(np.abs(raw))
print(f"RMS: {rms:.6f}, Peak: {peak:.6f}")

stream.stop_stream()
stream.close()
p.terminate()

if rms < 0.001:
    print("SILENT")
else:
    print("AUDIO CAPTURED OK!")
