import pickle

with open("datasets/BOP_DATASETS/ycbv/models/fps_points.pkl", "rb") as f:
    fps_data = pickle.load(f)

print(type(fps_data))
print(f"Number of objects: {len(fps_data)}")

# Inspect the first entry
for obj_id, points in fps_data.items():
    print(f"Object ID: {obj_id}")
    print(f"Points shape: {points.shape}")  # Usually (1000, 3)
    print(points[:5])  # Show first 5 points
    break
