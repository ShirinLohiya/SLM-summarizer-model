import sys
from model import ShortSumModel

def main():
    if len(sys.argv) < 2:
        print("Usage: python summarize.py <text_to_summarize> [model_path]")
        return

    text = sys.argv[1]
    model_path = sys.argv[2] if len(sys.argv) > 2 else "t5-small"

    print(f"Loading model from {model_path}...")
    slm = ShortSumModel.load(model_path) if model_path != "t5-small" else ShortSumModel(model_path)
    
    summary = slm.summarize(text)
    print("\n--- Summary ---")
    print(summary)
    print("----------------")

if __name__ == "__main__":
    main()
