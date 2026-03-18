from __future__ import annotations

from pathlib import Path

import streamlit as st

from outfit_recommender import OutfitRecommender


st.set_page_config(page_title="Visual Outfit Recommendation", layout="wide")
st.title("Visual Outfit Recommendation")
st.caption("Ask for outfits that match jewelry, cloth type, color, occasion, or style.")

default_query = "Suggest outfit that matches silver hoop earrings with black heels"
query = st.text_input("What do you want to match?", value=default_query)
number_of_recommendations = st.slider("Number of recommendations", min_value=1, max_value=12, value=6)

with st.sidebar:
    st.subheader("Settings")
    gender = st.selectbox("Gender", options=["Female", "Male"], index=0)
    persist_dir = st.text_input("Chroma persist directory", value="Notebooks/chroma_langchain_db")
    model_name = st.text_input("Embedding model", value="Qwen/Qwen3-Embedding-0.6B")
    llm_provider = st.selectbox("LLM provider", options=["openai", "google_genai"], index=0)
    default_llm_model = "gpt-5.4" if llm_provider == "openai" else "gemini-2.5-flash"
    llm_model = st.text_input("LLM model", value=default_llm_model)
    if gender == "Male":
        collection_name = "example_collection_2_button_chino"
        image_roots = ("2 button chino",)
    else:
        collection_name = "example_collection"
        image_roots = ("Tribal_Print_Dress",)

    st.caption(f"Collection in use: `{collection_name}`")
    st.caption(f"Image root in use: `{image_roots[0]}`")


@st.cache_resource(show_spinner=False)
def get_recommender(
    persist_directory: str,
    collection: str,
    model: str,
    roots: tuple[str, ...],
    llm_provider_name: str,
    llm_model_name: str,
) -> OutfitRecommender:
    return OutfitRecommender(
        persist_directory=persist_directory,
        collection_name=collection,
        image_roots=list(roots),
        model_name=model,
        llm_provider=llm_provider_name,
        llm_model=llm_model_name,
    )


if st.button("Get Recommendations", type="primary"):
    try:
        recommender = get_recommender(
            persist_dir,
            collection_name,
            model_name,
            image_roots,
            llm_provider,
            llm_model,
        )
        results = recommender.recommend(query, number_of_recommendations=number_of_recommendations)
    except Exception as exc:
        st.exception(exc)
        st.stop()

    st.subheader("Recommended Outfits")
    if not results:
        st.info("No matches found.")
    for idx, item in enumerate(results, start=1):
        title = f"Result {idx}"
        with st.container(border=True):
            col1, col2 = st.columns([1, 2])
            with col1:
                image_path = item.get("image_path")
                if image_path and Path(image_path).exists():
                    st.image(image_path, width="stretch")
                else:
                    st.warning("Image not found")
                    if image_path:
                        st.code(str(image_path))
            with col2:
                st.markdown(f"### {title}")
                if "recommendation_text" in item and item["recommendation_text"]:
                    st.write(item["recommendation_text"])

st.markdown("---")
st.caption("Tip: Try prompts like 'gold necklace for black evening dress' or 'casual outfit for pearl earrings'.")
