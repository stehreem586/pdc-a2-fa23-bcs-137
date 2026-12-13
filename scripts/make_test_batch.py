"""python3 scripts/make_test_batch.py  ->  data/batch_test1.csv (200 rows from YOUR train.txt)
Never name a test file batch_01.csv: that is the grader's name."""
import random, sys

name = sys.argv[1] if len(sys.argv) > 1 else "batch_test1"
ids = open("data/train.txt").read().split()
with open(f"data/{name}.csv", "w") as f:
    f.write("image_id,label\n")
    for i in random.sample(ids, 200):
        f.write(f"{i},{i.split('/')[0]}\n")
print(f"wrote data/{name}.csv")
