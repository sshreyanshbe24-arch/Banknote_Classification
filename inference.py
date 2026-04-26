import cv2
import time

cap = cv2.VideoCapture(0)

if not cap.isOpened():
    print("Camera not working ")
    exit()

prev_time = 0
fps_list = []
latency_list = []

while True:
    start_time = time.time()

    ret, frame = cap.read()
    if not ret:
        break

    # FPS calculation
    curr_time = time.time()
    fps = 1 / (curr_time - prev_time) if prev_time != 0 else 0
    prev_time = curr_time
    fps_list.append(fps)

    # Latency calculation
    latency = (time.time() - start_time) * 1000  # ms
    latency_list.append(latency)

    # Average latency (last 10 frames)
    recent_latencies = latency_list[-10:]
    avg_latency = sum(recent_latencies) / len(recent_latencies)

    # Display
    cv2.putText(frame, f"FPS: {int(fps)}", (20, 40),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.putText(frame, f"Latency: {int(avg_latency)} ms", (20, 80),
                cv2.FONT_HERSHEY_SIMPLEX, 1, (0,255,0), 2)

    cv2.imshow("Camera", frame)

    if cv2.waitKey(1) & 0xFF == 27:  # ESC
        break

cap.release()
cv2.destroyAllWindows()

# Save data
with open("fps_log.txt", "w") as f:
    for val in fps_list:
        f.write(f"{val}\n")

with open("latency_log.txt", "w") as f:
    for val in latency_list:
        f.write(f"{val}\n")

# Print averages
avg_fps = sum(fps_list) / len(fps_list)
avg_latency_total = sum(latency_list) / len(latency_list)

print(f"Average FPS: {avg_fps:.2f} 😎")
print(f"Average Latency: {avg_latency_total:.2f} ms ")