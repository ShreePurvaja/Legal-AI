from legal_summarizer import LegalSummarizer

# Use pretrained model
summarizer = LegalSummarizer(model_name='t5-small', use_gpu=False)

test_text = """
The appellant was convicted under Section 302 IPC for murder and sentenced to life imprisonment.
The appeal is against the conviction. The court held that the evidence was sufficient.
The appeal is dismissed.
"""

result = summarizer.summarize(test_text, max_length=80)
print(f"Summary: {result['summary']}")
print(f"Confidence: {result['confidence']:.3f}")