from langchain_community.document_loaders import PyPDFLoader
import os

pdf_dir = "data/pdfs"
output_txt_dir = "data/processed/pdf_txt"

os.makedirs(output_txt_dir, exist_ok=True)

for pdf_file in os.listdir(pdf_dir):
    if pdf_file.lower().endswith(".pdf"):
        pdf_path = os.path.join(pdf_dir, pdf_file)
        loader = PyPDFLoader(pdf_path)

        pages = loader.load_and_split()
        text = "\n".join(page.page_content for page in pages)

        output_path = os.path.join(
            output_txt_dir,
            pdf_file.replace(".pdf", ".txt")
        )

        with open(output_path, "w", encoding="utf-8") as f:
            f.write(text)

        print(f"Processed: {pdf_file}")
print("PDF to text conversion completed.")