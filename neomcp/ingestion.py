"""Document ingestion and chunking pipeline for the RAG chatbot system.

Supports PDF, DOCX, TXT, MD, HTML, CSV, JSON formats.
Implements recursive semantic chunking with configurable chunk_size and overlap.
Preserves metadata: source_file, page_number, chunk_index, section_heading.
"""

import csv
import json
import os
import re
from dataclasses import dataclass, field, asdict
from typing import Dict, List, Optional, Tuple
from xml.etree.ElementTree import ParseError

from bs4 import BeautifulSoup
import docx
import fitz  # PyMuPDF
import markdown


@dataclass
class Chunk:
    """A single chunk of text with associated metadata."""
    text: str
    metadata: Dict[str, any] = field(default_factory=dict)

    def to_dict(self) -> Dict[str, any]:
        return {"text": self.text, "metadata": self.metadata}


class DocumentParser:
    """Parses documents of various formats into raw text with metadata."""

    @staticmethod
    def parse_pdf(filepath: str) -> List[Dict[str, any]]:
        """Parse PDF using PyMuPDF. Returns list of {text, page_number} dicts."""
        pages = []
        try:
            doc = fitz.open(filepath)
            for page_num, page in enumerate(doc, 1):
                text = page.get_text().strip()
                if text:
                    pages.append({"text": text, "page_number": page_num, "source_file": os.path.basename(filepath)})
            doc.close()
        except Exception as e:
            print(f"  Error parsing PDF {filepath}: {e}")
        return pages

    @staticmethod
    def parse_docx(filepath: str) -> List[Dict[str, any]]:
        """Parse DOCX using python-docx. Returns list of {text, page_number} dicts."""
        pages = []
        try:
            doc = docx.Document(filepath)
            full_text = "\n".join([p.text for p in doc.paragraphs if p.text.strip()])
            if full_text:
                pages.append({"text": full_text, "page_number": 1, "source_file": os.path.basename(filepath)})
            # Also process tables
            for table in doc.tables:
                table_text = "\n".join([
                    "\t".join([cell.text for cell in row.cells])
                    for row in table.rows
                ])
                if table_text.strip():
                    pages.append({"text": table_text, "page_number": 1, "source_file": os.path.basename(filepath)})
        except Exception as e:
            print(f"  Error parsing DOCX {filepath}: {e}")
        return pages

    @staticmethod
    def parse_txt(filepath: str) -> List[Dict[str, any]]:
        """Parse plain text file."""
        try:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                text = f.read().strip()
            if text:
                return [{"text": text, "page_number": 1, "source_file": os.path.basename(filepath)}]
        except Exception as e:
            print(f"  Error parsing TXT {filepath}: {e}")
        return []

    @staticmethod
    def parse_md(filepath: str) -> List[Dict[str, any]]:
        """Parse Markdown file. Strip markdown formatting and return plain text."""
        try:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                md_text = f.read()
            # Convert to plain text by converting to HTML then extracting text
            html = markdown.markdown(md_text)
            soup = BeautifulSoup(html, "html.parser")
            text = soup.get_text().strip()
            if text:
                return [{"text": text, "page_number": 1, "source_file": os.path.basename(filepath)}]
        except Exception as e:
            print(f"  Error parsing MD {filepath}: {e}")
        return []

    @staticmethod
    def parse_html(filepath: str) -> List[Dict[str, any]]:
        """Parse HTML file using BeautifulSoup."""
        try:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                html_content = f.read()
            soup = BeautifulSoup(html_content, "html.parser")

            # Remove script and style elements
            for script in soup(["script", "style"]):
                script.decompose()

            text = soup.get_text(separator="\n", strip=True)
            if text:
                return [{"text": text, "page_number": 1, "source_file": os.path.basename(filepath)}]
        except Exception as e:
            print(f"  Error parsing HTML {filepath}: {e}")
        return []

    @staticmethod
    def parse_csv(filepath: str) -> List[Dict[str, any]]:
        """Parse CSV file. Each row becomes a separate text entry."""
        entries = []
        try:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                reader = csv.DictReader(f)
                for row_idx, row in enumerate(reader, 1):
                    row_text = "\n".join([f"{k}: {v}" for k, v in row.items() if v])
                    if row_text.strip():
                        entries.append({
                            "text": row_text,
                            "page_number": row_idx,
                            "source_file": os.path.basename(filepath),
                        })
        except Exception as e:
            print(f"  Error parsing CSV {filepath}: {e}")
        return entries

    @staticmethod
    def parse_json(filepath: str) -> List[Dict[str, any]]:
        """Parse JSON file. Converts to string representation."""
        try:
            with open(filepath, "r", encoding="utf-8", errors="replace") as f:
                data = json.load(f)

            # Handle both list and dict top-level structures
            entries = []
            if isinstance(data, list):
                for idx, item in enumerate(data, 1):
                    text = json.dumps(item, indent=2, ensure_ascii=False)
                    if text.strip():
                        entries.append({
                            "text": text,
                            "page_number": idx,
                            "source_file": os.path.basename(filepath),
                        })
            elif isinstance(data, dict):
                text = json.dumps(data, indent=2, ensure_ascii=False)
                entries.append({
                    "text": text,
                    "page_number": 1,
                    "source_file": os.path.basename(filepath),
                })
            return entries
        except Exception as e:
            print(f"  Error parsing JSON {filepath}: {e}")
        return []

    @staticmethod
    def parse(filepath: str) -> List[Dict[str, any]]:
        """Auto-detect file type and parse accordingly."""
        ext = os.path.splitext(filepath)[1].lower()
        parsers = {
            ".pdf": DocumentParser.parse_pdf,
            ".docx": DocumentParser.parse_docx,
            ".txt": DocumentParser.parse_txt,
            ".md": DocumentParser.parse_md,
            ".html": DocumentParser.parse_html,
            ".htm": DocumentParser.parse_html,
            ".csv": DocumentParser.parse_csv,
            ".json": DocumentParser.parse_json,
        }

        parser = parsers.get(ext)
        if parser:
            return parser(filepath)
        else:
            print(f"  Unsupported file type: {ext} for {filepath}")
            return []


class RecursiveChunker:
    """Recursively chunks text with configurable chunk_size and overlap."""

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.chunk_size = chunk_size
        self.overlap = overlap
        # Sentence-splitting pattern
        self.sentence_pattern = re.compile(r'(?<=[.!?])\s+(?=[A-Z])')

    def chunk_text(self, text: str, metadata: Dict[str, any]) -> List[Chunk]:
        """Split text into chunks using recursive semantic chunking."""
        if not text or len(text.strip()) == 0:
            return []

        chunks = []
        # First pass: split by paragraphs
        paragraphs = [p.strip() for p in text.split("\n\n") if p.strip()]

        if not paragraphs:
            paragraphs = [text.strip()]

        current_chunk = ""
        chunk_index = 0

        for para in paragraphs:
            # If single paragraph is too long, split by sentences
            if len(para) > self.chunk_size:
                sentences = self.sentence_pattern.split(para)
                for sent in sentences:
                    sent = sent.strip()
                    if not sent:
                        continue

                    if len(current_chunk) + len(sent) + 1 <= self.chunk_size:
                        current_chunk = (current_chunk + " " + sent).strip()
                    else:
                        # Save current chunk if non-empty
                        if current_chunk:
                            chunk_meta = dict(metadata)
                            chunk_meta["chunk_index"] = chunk_index
                            chunks.append(Chunk(text=current_chunk, metadata=chunk_meta))
                            chunk_index += 1

                        # Handle oversized sentence
                        if len(sent) > self.chunk_size:
                            # Split long sentence into smaller pieces
                            words = sent.split()
                            temp_chunk = ""
                            for word in words:
                                if len(temp_chunk) + len(word) + 1 <= self.chunk_size:
                                    temp_chunk = (temp_chunk + " " + word).strip()
                                else:
                                    if temp_chunk:
                                        chunk_meta = dict(metadata)
                                        chunk_meta["chunk_index"] = chunk_index
                                        chunks.append(Chunk(text=temp_chunk, metadata=chunk_meta))
                                        chunk_index += 1
                                    temp_chunk = word
                            if temp_chunk:
                                current_chunk = temp_chunk
                            else:
                                current_chunk = ""
                        else:
                            current_chunk = sent
            else:
                # Paragraph fits or we can add to current
                if len(current_chunk) + len(para) + 1 <= self.chunk_size:
                    current_chunk = (current_chunk + " " + para).strip()
                else:
                    # Save current chunk and start new one
                    if current_chunk:
                        chunk_meta = dict(metadata)
                        chunk_meta["chunk_index"] = chunk_index
                        chunks.append(Chunk(text=current_chunk, metadata=chunk_meta))
                        chunk_index += 1

                    # Apply overlap: start new chunk with trailing sentences from previous
                    if self.overlap > 0 and chunks:
                        last_chunk_text = chunks[-1].text
                        overlap_words = last_chunk_text.split()[-min(len(last_chunk_text.split()), self.overlap):]
                        overlap_text = " ".join(overlap_words)
                        current_chunk = overlap_text + " " + para
                        # Truncate if still over
                        if len(current_chunk) > self.chunk_size:
                            current_chunk = current_chunk[:self.chunk_size].rsplit(" ", 1)[0]
                    else:
                        current_chunk = para

        # Save the last chunk
        if current_chunk:
            chunk_meta = dict(metadata)
            chunk_meta["chunk_index"] = chunk_index
            chunks.append(Chunk(text=current_chunk, metadata=chunk_meta))

        return chunks

    def extract_section_heading(self, text: str) -> str:
        """Extract section heading from text if present (lines starting with # or ## etc.)."""
        lines = text.strip().split("\n")
        for line in lines:
            line = line.strip()
            if line.startswith("#"):
                return line.strip("#").strip()
        return ""

    def chunk_document_pages(self, pages: List[Dict[str, any]]) -> List[Chunk]:
        """Chunk document pages into smaller pieces with metadata."""
        all_chunks = []
        for page_data in pages:
            text = page_data["text"]
            metadata = {
                "source_file": page_data.get("source_file", "unknown"),
                "page_number": page_data.get("page_number", 1),
            }

            # Try to extract section heading from beginning of text
            section_heading = self.extract_section_heading(text)
            if section_heading:
                metadata["section_heading"] = section_heading

            chunks = self.chunk_text(text, metadata)
            all_chunks.extend(chunks)

        return all_chunks


class DocumentIngestor:
    """Main orchestrator for document ingestion."""

    def __init__(self, chunk_size: int = 512, overlap: int = 64):
        self.parser = DocumentParser()
        self.chunker = RecursiveChunker(chunk_size=chunk_size, overlap=overlap)

    def ingest_file(self, filepath: str) -> List[Chunk]:
        """Ingest a single file: parse + chunk."""
        filename = os.path.basename(filepath)
        print(f"  Parsing: {filename}")
        pages = self.parser.parse(filepath)
        if not pages:
            print(f"  Warning: No content extracted from {filename}")
            return []

        chunks = self.chunker.chunk_document_pages(pages)
        print(f"  Generated {len(chunks)} chunks from {filename}")
        return chunks

    def ingest_directory(self, directory: str) -> List[Chunk]:
        """Walk a directory and ingest all supported files."""
        supported_exts = {".pdf", ".docx", ".txt", ".md", ".html", ".htm", ".csv", ".json"}
        all_chunks = []

        if not os.path.exists(directory):
            print(f"Directory not found: {directory}")
            return []

        for root, _, files in os.walk(directory):
            for filename in sorted(files):
                ext = os.path.splitext(filename)[1].lower()
                if ext in supported_exts:
                    filepath = os.path.join(root, filename)
                    chunks = self.ingest_file(filepath)
                    all_chunks.extend(chunks)

        print(f"\nTotal chunks from {directory}: {len(all_chunks)}")
        return all_chunks


def parse_document(filepath: str, chunk_size: int = 512, overlap: int = 64) -> List[Chunk]:
    """Parse a document file into chunks.

    Args:
        filepath: Path to the document file.
        chunk_size: Maximum chunk size in characters.
        overlap: Overlap between chunks.

    Returns:
        List of Chunk objects.
    """
    ingestor = DocumentIngestor(chunk_size=chunk_size, overlap=overlap)
    return ingestor.ingest_file(filepath)


def generate_sample_documents(output_dir: str = None):
    """Generate sample documents for testing the ingestion pipeline."""
    if output_dir is None:
        output_dir = os.path.join(os.path.dirname(os.path.abspath(__file__)), "input_docs")
    os.makedirs(output_dir, exist_ok=True)

    # 1. Sample TXT document
    txt_content = """Artificial Intelligence: A Comprehensive Overview

Introduction

Artificial Intelligence (AI) is a branch of computer science that aims to create intelligent machines that can perform tasks that typically require human intelligence. These tasks include learning, reasoning, problem-solving, perception, and language understanding.

History of AI

The field of AI was formally founded in 1956 at a conference at Dartmouth College. The early pioneers of AI included John McCarthy, Marvin Minsky, Allen Newell, and Herbert Simon. They were optimistic about the potential of AI and predicted that machines would be capable of performing any intellectual work that humans can do within a few decades.

However, progress was slower than expected. The field went through several "AI winters" where funding and interest declined due to unmet expectations. Despite these setbacks, research continued and led to important breakthroughs.

Machine Learning

Machine Learning (ML) is a subset of AI that focuses on the development of algorithms that allow computers to learn from and make predictions or decisions based on data. ML algorithms build a mathematical model based on training data to make predictions or decisions without being explicitly programmed to do so.

There are three main types of machine learning:
1. Supervised Learning: The algorithm is trained on labeled data, where the desired output is known.
2. Unsupervised Learning: The algorithm is trained on unlabeled data and must find patterns on its own.
3. Reinforcement Learning: The algorithm learns by interacting with an environment and receiving rewards or penalties.

Deep Learning

Deep Learning is a subset of machine learning that uses artificial neural networks with multiple layers (hence "deep") to progressively extract higher-level features from raw input. Deep learning has been particularly successful in image recognition, natural language processing, and speech recognition.

Applications of AI

AI has numerous applications across various industries:
- Healthcare: AI is used for medical diagnosis, drug discovery, and personalized medicine.
- Finance: AI powers fraud detection, algorithmic trading, and risk assessment.
- Transportation: Self-driving cars use AI for navigation and obstacle avoidance.
- Education: AI-powered tutoring systems provide personalized learning experiences.
- Entertainment: Recommendation systems on streaming platforms use AI to suggest content.

Ethical Considerations

As AI becomes more powerful, ethical considerations become increasingly important. Key concerns include:
- Bias and Fairness: AI systems can perpetuate and amplify existing biases in training data.
- Privacy: AI systems often require large amounts of data, raising privacy concerns.
- Accountability: Determining responsibility for AI decisions is challenging.
- Job Displacement: AI automation may displace workers in certain industries.

The Future of AI

The future of AI is both exciting and uncertain. Researchers continue to push the boundaries of what is possible, developing more capable and general-purpose AI systems. Ensuring that AI development benefits all of humanity remains a central challenge for the field.
"""

    # 2. Sample Markdown document
    md_content = """# Climate Change: Science and Solutions

## The Science of Climate Change

Climate change refers to long-term shifts in temperatures and weather patterns. Such shifts can be natural, but since the 1800s, human activities have been the main driver of climate change, primarily due to the burning of fossil fuels (like coal, oil, and gas), which produces heat-trapping gases.

### Greenhouse Gases

The main greenhouse gases that cause climate change include:

- **Carbon Dioxide (CO2)**: Released through burning fossil fuels, deforestation, and industrial processes.
- **Methane (CH4)**: Emitted from agriculture, livestock, and landfills.
- **Nitrous Oxide (N2O)**: Released from agricultural fertilizers and industrial processes.
- **Fluorinated Gases**: Synthetic gases used in refrigeration and industrial applications.

## Effects of Climate Change

The effects of climate change are already being observed worldwide:

1. **Rising Temperatures**: Global average temperature has increased by about 1.1°C since pre-industrial times.
2. **Melting Ice**: Polar ice caps and glaciers are melting at accelerated rates.
3. **Sea Level Rise**: Global sea levels have risen by about 20 cm over the past century.
4. **Extreme Weather**: More frequent and intense heatwaves, hurricanes, floods, and droughts.
5. **Ecosystem Disruption**: Many species are losing their habitats and facing extinction.

## Solutions to Climate Change

### Mitigation Strategies

Mitigation involves reducing greenhouse gas emissions to limit the extent of climate change:

- Transition to renewable energy sources (solar, wind, hydroelectric, geothermal)
- Improve energy efficiency in buildings, transportation, and industry
- Electrify transportation with electric vehicles
- Protect and restore forests (carbon sinks)
- Develop carbon capture and storage technologies
- Adopt sustainable agricultural practices

### Adaptation Strategies

Adaptation involves preparing for the effects of climate change that are already happening:

- Build sea walls and improve drainage systems
- Develop drought-resistant crops
- Improve early warning systems for extreme weather
- Design buildings and infrastructure for changing climate conditions
- Protect coastal ecosystems (mangroves, coral reefs)

## International Cooperation

Climate change is a global problem that requires international cooperation. The Paris Agreement, adopted in 2015, is an international treaty that aims to limit global warming to well below 2°C above pre-industrial levels. Nearly every country in the world has ratified this agreement.

## Conclusion

Addressing climate change requires urgent action at all levels -- from individual lifestyle changes to national policies and international cooperation. While the challenge is immense, the technologies and strategies needed to address it exist today. What is needed is the political will and collective commitment to implement them.
"""

    # 3. Sample HTML document
    html_content = """<!DOCTYPE html>
<html>
<head>
    <title>World History Summary</title>
</head>
<body>
    <h1>World History: Key Periods and Events</h1>

    <h2>Ancient Civilizations (3500 BCE - 500 BCE)</h2>
    <p>The earliest civilizations emerged in river valleys around the world. The Mesopotamian civilization developed between the Tigris and Euphrates rivers, while Ancient Egypt flourished along the Nile River. The Indus Valley civilization in South Asia and the Shang dynasty in China were also among the earliest complex societies.</p>
    <p>These civilizations developed writing systems, organized governments, monumental architecture, and complex trade networks. The invention of writing, particularly cuneiform in Mesopotamia and hieroglyphics in Egypt, marked a crucial turning point in human history.</p>

    <h2>Classical Period (500 BCE - 500 CE)</h2>
    <p>The classical period saw the rise of great empires and philosophical traditions. Ancient Greece developed democracy, philosophy, and drama. The Roman Empire built an extensive legal system, roads, and aqueducts. In Asia, the Han dynasty in China and the Gupta Empire in India made advancements in science, mathematics, and literature.</p>

    <h2>Middle Ages (500 CE - 1500 CE)</h2>
    <p>The Middle Ages in Europe were characterized by feudalism, the rise of Christianity, and the growth of trade routes. The Islamic Golden Age saw advancements in mathematics, astronomy, medicine, and philosophy. In East Asia, the Tang and Song dynasties in China experienced periods of cultural and technological flourishing.</p>

    <h2>Renaissance and Exploration (1400 CE - 1700 CE)</h2>
    <p>The Renaissance began in Italy and spread across Europe, marking a rebirth of art, science, and learning. Figures like Leonardo da Vinci, Michelangelo, and Galileo Galilei transformed Western culture. The Age of Exploration led to European colonization of the Americas, Africa, and Asia, reshaping global trade and power dynamics.</p>

    <h2>Industrial Revolution (1760 CE - 1840 CE)</h2>
    <p>The Industrial Revolution began in Britain and transformed society through mechanization, factory production, and new energy sources like steam power. This period saw rapid urbanization, technological innovation, and significant social changes, including the rise of the working class and labor movements.</p>

    <h2>Modern Era (1900 CE - Present)</h2>
    <p>The 20th century was marked by two world wars, the Cold War, decolonization, and rapid technological advancement. The digital revolution of the late 20th and early 21st centuries has transformed communication, commerce, and daily life. Globalization has connected the world's economies and cultures more than ever before.</p>
</body>
</html>
"""

    # 4. Sample JSON document
    json_content = {
        "company": "TechCorp Industries",
        "description": "A leading technology company specializing in AI and cloud computing",
        "departments": [
            {
                "name": "Engineering",
                "head": "Dr. Sarah Chen",
                "employees": 250,
                "teams": ["Frontend", "Backend", "DevOps", "Security"]
            },
            {
                "name": "Research",
                "head": "Prof. James Wilson",
                "employees": 80,
                "focus_areas": ["Natural Language Processing", "Computer Vision", "Reinforcement Learning"]
            },
            {
                "name": "Operations",
                "head": "Maria Rodriguez",
                "employees": 120,
                "responsibilities": ["Infrastructure", "Customer Support", "HR", "Finance"]
            }
        ],
        "products": [
            {"name": "CloudAI Platform", "launch_year": 2022, "revenue": "$50M"},
            {"name": "SecureData Vault", "launch_year": 2023, "revenue": "$30M"}
        ]
    }

    # 5. Sample CSV content
    csv_content = """Product,Category,Price,Stock,Rating
Wireless Headphones,Electronics,79.99,150,4.5
Running Shoes,Sports,129.99,200,4.7
Coffee Maker,Kitchen,49.99,80,4.3
Desk Lamp,Home,34.99,120,4.1
Yoga Mat,Sports,24.99,300,4.6
Backpack,Accessories,59.99,90,4.4
Water Bottle,Sports,19.99,500,4.2
Plant Pot,Home,14.99,250,4.0
"""

    # Write files
    files = {
        "sample_ai_overview.txt": txt_content,
        "sample_climate_change.md": md_content,
        "sample_world_history.html": html_content,
        "sample_company_data.json": json.dumps(json_content, indent=2),
        "sample_products.csv": csv_content,
    }

    created = []
    for filename, content in files.items():
        filepath = os.path.join(output_dir, filename)
        with open(filepath, "w", encoding="utf-8") as f:
            f.write(content)
        print(f"  Created: {filepath}")
        created.append(filepath)

    # Create a simple DOCX file
    docx_path = os.path.join(output_dir, "sample_science.docx")
    try:
        from docx import Document
        doc = Document()
        doc.add_heading("Introduction to Computer Science", level=1)
        doc.add_paragraph(
            "Computer science is the study of computation, automation, and information. "
            "It spans theoretical disciplines like algorithms and data structures to practical "
            "disciplines like software engineering and computer architecture."
        )
        doc.add_heading("Data Structures", level=2)
        doc.add_paragraph(
            "Data structures are a fundamental concept in computer science. They are ways of "
            "organizing and storing data so that it can be accessed and modified efficiently. "
            "Common data structures include arrays, linked lists, stacks, queues, trees, and graphs."
        )
        doc.add_heading("Algorithms", level=2)
        doc.add_paragraph(
            "Algorithms are step-by-step procedures for solving problems. They are essential "
            "for computer programming and are used in everything from simple calculations to "
            "complex machine learning models. Important algorithm categories include sorting, "
            "searching, dynamic programming, and graph algorithms."
        )
        doc.add_heading("Software Engineering", level=2)
        doc.add_paragraph(
            "Software engineering is the systematic application of engineering approaches to "
            "software development. It involves requirements analysis, design, implementation, "
            "testing, and maintenance. Modern software engineering practices include agile "
            "development, version control, continuous integration, and automated testing."
        )
        doc.save(docx_path)
        print(f"  Created: {docx_path}")
        created.append(docx_path)
    except Exception as e:
        print(f"  Error creating DOCX: {e}")

    # Create a simple PDF file
    pdf_path = os.path.join(output_dir, "sample_health.pdf")
    try:
        import fitz  # PyMuPDF
        doc = fitz.open()
        page = doc.new_page()

        title = "Guide to Healthy Living"
        content = (
            "A balanced diet is essential for maintaining good health. It should include "
            "a variety of foods from all major food groups: fruits, vegetables, grains, "
            "protein sources, and dairy. Eating a rainbow of colorful fruits and vegetables "
            "ensures you get a wide range of essential vitamins and minerals.\n\n"
            "Regular physical activity is crucial for overall health. Adults should aim for "
            "at least 150 minutes of moderate-intensity aerobic activity per week, along with "
            "muscle-strengthening activities on two or more days per week. Exercise improves "
            "cardiovascular health, strengthens bones and muscles, and supports mental health.\n\n"
            "Mental health is just as important as physical health. Practices like mindfulness "
            "meditation, adequate sleep (7-9 hours per night), stress management techniques, "
            "and maintaining social connections all contribute to psychological well-being.\n\n"
            "Preventive healthcare includes regular check-ups, vaccinations, and health "
            "screenings. Early detection of health issues often leads to better outcomes. "
            "It is also important to avoid harmful habits like smoking, excessive alcohol "
            "consumption, and prolonged sedentary behavior.\n\n"
            "Staying hydrated is vital for bodily functions. Water helps regulate body "
            "temperature, transport nutrients, and remove waste. The general recommendation "
            "is to drink about 8 cups (2 liters) of water per day, though individual needs may vary."
        )

        page.insert_text(fitz.Point(72, 72), title, fontsize=18, fontname="helv")
        page.insert_text(fitz.Point(72, 120), content, fontsize=11, fontname="helv")

        # Add a second page
        page2 = doc.new_page()
        page2.insert_text(
            fitz.Point(72, 72),
            "Common Health Myths Debunked",
            fontsize=18,
            fontname="helv"
        )
        myth_content = (
            "Myth 1: You need to drink 8 glasses of water a day. While staying hydrated is "
            "important, the exact amount varies by person, activity level, and climate. Your "
            "body's thirst mechanism is a good indicator of when you need water.\n\n"
            "Myth 2: Cracking your knuckles causes arthritis. Research has shown no connection "
            "between knuckle cracking and arthritis. The sound comes from gas bubbles bursting "
            "in the joint fluid.\n\n"
            "Myth 3: Eating eggs raises your cholesterol significantly. While eggs contain "
            "dietary cholesterol, they have minimal effect on blood cholesterol for most people. "
            "They are a nutritious food rich in protein and vitamins."
        )
        page2.insert_text(fitz.Point(72, 120), myth_content, fontsize=11, fontname="helv")

        doc.save(pdf_path)
        doc.close()
        print(f"  Created: {pdf_path}")
        created.append(pdf_path)
    except Exception as e:
        print(f"  Error creating PDF: {e}")

    print(f"\nGenerated {len(created)} sample documents in {output_dir}")
    return created


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Document ingestion test")
    parser.add_argument("--generate-samples", action="store_true", help="Generate sample documents")
    parser.add_argument("--dir", type=str, default=None, help="Directory to ingest")
    parser.add_argument("--file", type=str, default=None, help="Single file to ingest")
    parser.add_argument("--chunk-size", type=int, default=512, help="Chunk size (chars)")
    parser.add_argument("--overlap", type=int, default=64, help="Chunk overlap (chars)")

    args = parser.parse_args()

    if args.generate_samples:
        generate_sample_documents()
    elif args.file:
        ingestor = DocumentIngestor(chunk_size=args.chunk_size, overlap=args.overlap)
        chunks = ingestor.ingest_file(args.file)
        print(f"\n=== Results for {args.file} ===")
        print(f"Total chunks: {len(chunks)}")
        for i, chunk in enumerate(chunks[:3]):
            print(f"\nChunk {i}:")
            print(f"  Text: {chunk.text[:100]}...")
            print(f"  Metadata: {chunk.metadata}")
    elif args.dir:
        ingestor = DocumentIngestor(chunk_size=args.chunk_size, overlap=args.overlap)
        chunks = ingestor.ingest_directory(args.dir)
        print(f"\n=== Results ===")
        print(f"Total chunks: {len(chunks)}")
        for i, chunk in enumerate(chunks[:5]):
            print(f"\nChunk {i}:")
            print(f"  Text: {chunk.text[:120]}...")
            print(f"  Metadata: {chunk.metadata}")
    else:
        print("Running sample generation + ingestion test")
        generate_sample_documents()
        ingestor = DocumentIngestor(chunk_size=512, overlap=64)
        dir_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "input_docs")
        chunks = ingestor.ingest_directory(dir_path)
        print(f"\n=== Verification ===")
        print(f"Total chunks: {len(chunks)}")
        # Show metadata for first few chunks
        for i, chunk in enumerate(chunks[:5]):
            print(f"\nChunk {i}:")
            print(f"  Text preview: {chunk.text[:100]}...")
            print(f"  Metadata: {chunk.metadata}")
        # Verify all chunks have required metadata
        required_fields = ["source_file", "page_number", "chunk_index"]
        for field in required_fields:
            missing = [c for c in chunks if field not in c.metadata]
            if missing:
                print(f"  Warning: {len(missing)} chunks missing '{field}'")
            else:
                print(f"  All {len(chunks)} chunks have '{field}' ✓")
        print("\nIngestion test complete!")