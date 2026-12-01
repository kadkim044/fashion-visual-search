import requests
import time
import statistics
URL="http://127.0.0.1:8000/search"
IMAGE_PATH="data/raw/images/1577.jpg"
N_REQUESTS=10
durations=[]
with open(IMAGE_PATH,"rb") as image:
    for i in range(N_REQUESTS):
        image.seek(0)
        start=time.perf_counter()
        response=requests.post(
            URL,
            files={"file":("1577.jpg",image,"image/jpg")},
            params={"k":N_REQUESTS},
            timeout=60
        )
        end=time.perf_counter()
        response.raise_for_status()
        durations.append(end-start)
        print(f"Request {i+1}: {durations[-1]:.4f} seconds")
print("\n--- Benchmark results ---")
print(f"Average: {statistics.mean(durations):.4f} seconds")
print(f"Minimum: {min(durations):.4f} seconds")
print(f"Maximum: {max(durations):.4f} seconds")