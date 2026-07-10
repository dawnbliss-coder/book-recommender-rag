"""
LLM Book Recommender - Gradio dashboard.

Loads book metadata (with precomputed category and emotion labels),
builds a semantic vector index over book descriptions, and serves an
interactive Gradio UI for finding books by natural-language description,
category, and emotional tone.
"""

import numpy as np
import pandas as pd
from langchain_chroma import Chroma
from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_text_splitters import CharacterTextSplitter

import gradio as gr

BOOKS_CSV = "books_with_emotions.csv"
DESCRIPTIONS_FILE = "tagged_description.txt"
COVER_PLACEHOLDER = "cover-not-found.jpg"
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"

TONE_TO_EMOTION = {
    "Happy": "joy",
    "Surprising": "surprise",
    "Angry": "anger",
    "Suspenseful": "fear",
    "Sad": "sadness",
}


def load_books(path: str) -> pd.DataFrame:
    books = pd.read_csv(path)

    # Request a larger thumbnail from Google Books, falling back to a
    # local placeholder image when no thumbnail URL is available.
    large_thumbnail = books["thumbnail"] + "&fife=w800"
    books["large_thumbnail"] = np.where(
        books["thumbnail"].isna(),
        COVER_PLACEHOLDER,
        large_thumbnail,
    )
    return books


def build_vector_store(descriptions_path: str) -> Chroma:
    raw_documents = TextLoader(descriptions_path, encoding="utf-8").load()
    text_splitter = CharacterTextSplitter(separator="\n", chunk_size=0, chunk_overlap=0)
    documents = text_splitter.split_documents(raw_documents)
    embedding = HuggingFaceEmbeddings(model_name=EMBEDDING_MODEL)
    return Chroma.from_documents(documents, embedding)


books = load_books(BOOKS_CSV)
db_books = build_vector_store(DESCRIPTIONS_FILE)


def retrieve_semantic_recommendations(
        query: str,
        category: str = "All",
        tone: str = "All",
        initial_top_k: int = 50,
        final_top_k: int = 16,
) -> pd.DataFrame:
    recs = db_books.similarity_search(query, k=initial_top_k)
    isbns = [int(rec.page_content.strip('"').split()[0]) for rec in recs]

    book_recs = books[books["isbn13"].isin(isbns)].head(initial_top_k).copy()

    if category != "All":
        book_recs = book_recs[book_recs["simple_categories"] == category]
    book_recs = book_recs.head(final_top_k)

    emotion_column = TONE_TO_EMOTION.get(tone)
    if emotion_column:
        book_recs = book_recs.sort_values(by=emotion_column, ascending=False)

    return book_recs


def browse_books(
        category: str = "All",
        tone: str = "All",
        final_top_k: int = 16,
) -> pd.DataFrame:
    """Filter the full catalog by category/tone without a semantic search query."""
    book_recs = books.copy()

    if category != "All":
        book_recs = book_recs[book_recs["simple_categories"] == category]

    emotion_column = TONE_TO_EMOTION.get(tone)
    if emotion_column:
        book_recs = book_recs.sort_values(by=emotion_column, ascending=False)
    else:
        book_recs = book_recs.sort_values(by="average_rating", ascending=False)

    return book_recs.head(final_top_k)


def format_authors(authors) -> str:
    if pd.isna(authors):
        return "Unknown author"
    authors_split = str(authors).split(";")
    if len(authors_split) == 1:
        return authors_split[0]
    if len(authors_split) == 2:
        return f"{authors_split[0]} and {authors_split[1]}"
    return f"{', '.join(authors_split[:-1])}, and {authors_split[-1]}"


def recommend_books(query: str, category: str, tone: str):
    if not query or not query.strip():
        recommendations = browse_books(category, tone)
    else:
        recommendations = retrieve_semantic_recommendations(query, category, tone)

    results = []

    for _, row in recommendations.iterrows():
        description_words = str(row["description"]).split()
        truncated_description = " ".join(description_words[:30]) + "..."

        authors_str = format_authors(row["authors"])
        caption = f"{row['title']} by {authors_str}: {truncated_description}"
        results.append((row["large_thumbnail"], caption))

    return results


categories = ["All"] + sorted(books["simple_categories"].dropna().unique())
tones = ["All"] + list(TONE_TO_EMOTION.keys())

THEME = gr.themes.Base(
    primary_hue=gr.themes.colors.teal,
    neutral_hue=gr.themes.colors.slate,
    font=[gr.themes.GoogleFont("Inter"), "system-ui", "sans-serif"],
    font_mono=[gr.themes.GoogleFont("IBM Plex Mono"), "monospace"],
).set(
    # Every token below is set for BOTH light and dark mode to the same
    # warm-light value, so the UI looks identical regardless of the
    # visitor's OS/browser color-scheme preference.
    body_background_fill="#FAF8F3",
    body_background_fill_dark="#FAF8F3",
    background_fill_primary="#FFFFFF",
    background_fill_primary_dark="#FFFFFF",
    background_fill_secondary="#F1EEE5",
    background_fill_secondary_dark="#F1EEE5",
    border_color_primary="#E1DCCC",
    border_color_primary_dark="#E1DCCC",
    border_color_accent="#2F6F62",
    border_color_accent_dark="#2F6F62",
    block_background_fill="#FFFFFF",
    block_background_fill_dark="#FFFFFF",
    block_border_color="#E1DCCC",
    block_border_color_dark="#E1DCCC",
    block_label_background_fill="#FFFFFF",
    block_label_background_fill_dark="#FFFFFF",
    block_label_text_color="#2F6F62",
    block_label_text_color_dark="#2F6F62",
    block_title_text_color="#22293B",
    block_title_text_color_dark="#22293B",
    body_text_color="#22293B",
    body_text_color_dark="#22293B",
    body_text_color_subdued="#6B7280",
    body_text_color_subdued_dark="#6B7280",
    input_background_fill="#FFFFFF",
    input_background_fill_dark="#FFFFFF",
    input_border_color="#E1DCCC",
    input_border_color_dark="#E1DCCC",
    input_placeholder_color="#9A9584",
    input_placeholder_color_dark="#9A9584",
    button_primary_background_fill="#2F6F62",
    button_primary_background_fill_dark="#2F6F62",
    button_primary_background_fill_hover="#3A8474",
    button_primary_background_fill_hover_dark="#3A8474",
    button_primary_text_color="#FFFFFF",
    button_primary_text_color_dark="#FFFFFF",
    button_primary_border_color="#2F6F62",
    button_primary_border_color_dark="#2F6F62",
    button_secondary_background_fill="#F1EEE5",
    button_secondary_background_fill_dark="#F1EEE5",
    button_secondary_text_color="#22293B",
    button_secondary_text_color_dark="#22293B",
    button_secondary_border_color="#E1DCCC",
    button_secondary_border_color_dark="#E1DCCC",
    panel_background_fill="#FFFFFF",
    panel_background_fill_dark="#FFFFFF",
    panel_border_color="#E1DCCC",
    panel_border_color_dark="#E1DCCC",
    checkbox_background_color="#FFFFFF",
    checkbox_background_color_dark="#FFFFFF",
    checkbox_border_color="#E1DCCC",
    checkbox_border_color_dark="#E1DCCC",
    slider_color="#2F6F62",
    slider_color_dark="#2F6F62",
    shadow_drop="0 1px 3px rgba(34, 41, 59, 0.08)",
)

CSS = """
@import url('https://fonts.googleapis.com/css2?family=Playfair+Display:wght@600;700&display=swap');

/* Hard overrides so nothing can fall back to Gradio's built-in dark
   palette, no matter what the visitor's OS color-scheme is set to. */
:root, .dark, gradio-app {
    --body-background-fill: #FAF8F3 !important;
    --background-fill-primary: #FFFFFF !important;
    --background-fill-secondary: #F1EEE5 !important;
    --border-color-primary: #E1DCCC !important;
    --block-background-fill: #FFFFFF !important;
    --block-border-color: #E1DCCC !important;
    --block-label-background-fill: #FFFFFF !important;
    --block-label-text-color: #2F6F62 !important;
    --block-title-text-color: #22293B !important;
    --body-text-color: #22293B !important;
    --body-text-color-subdued: #6B7280 !important;
    --input-background-fill: #FFFFFF !important;
    --input-border-color: #E1DCCC !important;
    --input-placeholder-color: #9A9584 !important;
    --neutral-50: #FFFFFF !important;
    --neutral-100: #F1EEE5 !important;
    --neutral-800: #22293B !important;
    --neutral-950: #22293B !important;
}

body, .gradio-container {
    background: #FAF8F3 !important;
    color: #22293B !important;
}

/* Dropdown / select fields: force readable text on a light background
   everywhere - closed state, open menu, and each option row. */
.gradio-container select,
.gradio-container input,
.gradio-container textarea,
.gradio-container .wrap-inner,
.gradio-container ul.options,
.gradio-container ul.options li,
.gradio-container ul.options li.item {
    background-color: #FFFFFF !important;
    color: #22293B !important;
}
.gradio-container ul.options li.item.selected,
.gradio-container ul.options li.item:hover {
    background-color: #F1EEE5 !important;
    color: #22293B !important;
}

.app-header h1 {
    font-family: 'Playfair Display', serif !important;
    font-size: 2.4rem !important;
    font-weight: 700 !important;
    color: #22293B !important;
    margin-bottom: 0.1em !important;
}
.app-header p {
    color: #6B7280 !important;
    font-size: 1rem !important;
    margin-top: 0 !important;
}
.search-row {
    background: #FFFFFF !important;
    border: 1px solid #E1DCCC;
    border-radius: 14px;
    padding: 20px 20px 8px 20px;
    margin-bottom: 8px;
    box-shadow: 0 1px 3px rgba(34, 41, 59, 0.06);
}
.results-heading h2 {
    font-family: 'Playfair Display', serif !important;
    color: #22293B !important;
    border-top: 1px solid #E1DCCC;
    padding-top: 20px;
    margin-top: 12px !important;
}
#find-btn {
    font-weight: 600 !important;
}
"""

with gr.Blocks(theme=THEME, css=CSS, title="LLM Book Recommender") as dashboard:
    with gr.Column(elem_classes="app-header"):
        gr.Markdown("# LLM Book Recommender")
        gr.Markdown("Describe the book you're in the mood for, then narrow it down by category and tone.")

    with gr.Column(elem_classes="search-row"):
        user_query = gr.Textbox(
            label="Describe a book",
            placeholder="e.g., A story about forgiveness",
            show_label=True,
        )
        with gr.Row():
            category_dropdown = gr.Dropdown(choices=categories, label="Category", value="All")
            tone_dropdown = gr.Dropdown(choices=tones, label="Emotional tone", value="All")
        submit_button = gr.Button("Find recommendations", variant="primary", elem_id="find-btn")

    with gr.Column(elem_classes="results-heading"):
        gr.Markdown("## Recommendations")
    output = gr.Gallery(label="Recommended books", columns=4, rows=2, height="auto", object_fit="cover")

    submit_button.click(
        fn=recommend_books,
        inputs=[user_query, category_dropdown, tone_dropdown],
        outputs=output,
    )
    user_query.submit(
        fn=recommend_books,
        inputs=[user_query, category_dropdown, tone_dropdown],
        outputs=output,
    )
    category_dropdown.change(
        fn=recommend_books,
        inputs=[user_query, category_dropdown, tone_dropdown],
        outputs=output,
    )
    tone_dropdown.change(
        fn=recommend_books,
        inputs=[user_query, category_dropdown, tone_dropdown],
        outputs=output,
    )

if __name__ == "__main__":
    dashboard.launch()