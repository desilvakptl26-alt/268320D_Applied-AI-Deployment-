import os

print("=" * 50)
print("Predictive Maintenance Pipeline")
print("=" * 50)

print("Step 1 : Training model")
os.system("python src/train.py")

print("Step 2 : Evaluating model")
os.system("python src/evaluate.py")

print("Step 3 : Registering model")
os.system("python pipeline/register_model.py")

print("=" * 50)
print("Pipeline Completed Successfully")
print("=" * 50)