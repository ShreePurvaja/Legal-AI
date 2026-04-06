import boto3
from botocore import UNSIGNED
from botocore.config import Config

s3 = boto3.client("s3", config=Config(signature_version=UNSIGNED))

bucket = "indian-high-court-judgments"
prefix = "data/pdf/year=2020/"

benches = set()

continuation_token = None

while True:

    if continuation_token:
        response = s3.list_objects_v2(
            Bucket=bucket,
            Prefix=prefix,
            ContinuationToken=continuation_token
        )
    else:
        response = s3.list_objects_v2(
            Bucket=bucket,
            Prefix=prefix
        )

    for obj in response.get("Contents", []):

        key = obj["Key"]

        if not key.endswith(".pdf"):
            continue

        parts = key.split("/")

        if len(parts) > 4:
            bench = parts[4].replace("bench=", "")
            benches.add(bench)

    if response.get("IsTruncated"):
        continuation_token = response["NextContinuationToken"]
    else:
        break


print("\nAvailable benches:\n")

for bench in sorted(benches):
    print(bench)