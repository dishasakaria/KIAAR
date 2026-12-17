from pygrabber.dshow_graph import FilterGraph


graph = FilterGraph()
devices = graph.get_input_devices()

print("=" * 60)
print("DirectShow Camera Devices")
print("=" * 60)

if not devices:
    print("No DirectShow camera devices found.")

else:
    for index, device in enumerate(devices):
        print(f"Camera {index}: {device}")

print("=" * 60)