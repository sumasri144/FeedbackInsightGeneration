import streamlit as st
import pandas as pd
import plotly.express as px
from vector_engine import VectorEngine
from rag_engine import RAGEngine

from config import ANALYZED_DATA_PATH, CHROMA_DB_PATH

# Run locally with: streamlit run app/main.py

# Page Config
st.set_page_config(page_title="ReviewLens - Dashboard", layout="wide")

# I added some custom CSS to improve the visual appeal of the dashboard. 
st.markdown("""
    <style>
    .main { background-color: #f5f7f9; }
    .stMetric { background-color: #ffffff; padding: 15px; border-radius: 10px; box-shadow: 0 2px 4px rgba(0,0,0,0.05); }
    </style>
    """, unsafe_allow_html=True)

st.title("ReviewLens: Smart Customer Feedback Analyzer")

# Uploading and Caching Data 
@st.cache_data
def load_data():
    df = pd.read_csv(ANALYZED_DATA_PATH)
    return df

df = load_data()

# Caching Engines (For speed)
@st.cache_resource
def load_engines():
    return VectorEngine(db_path=CHROMA_DB_PATH), RAGEngine()

v_engine, rag_engine = load_engines()

# --- TOP PANEL: METRICS (KPIs) --- ENG: 

st.subheader("Executive Summary")
col1, col2, col3, col4 = st.columns(4)

pos_ratio = (df['sentiment_label'] == "positive").mean()
neg_ratio = (df['sentiment_label'] == "negative").mean()
insight_score = pos_ratio - neg_ratio

with col1:
    st.metric("Total Reviews", len(df))
with col2:
    st.metric("Avg Consistency", f"{df['consistency_score'].mean():.2f}")
with col3:
    st.metric("Insight Score (P-N)", f"{insight_score:.2f}")
with col4:
    st.metric("Negative Ratio", f"%{neg_ratio*100:.1f}")

# --- MIDDLE PANEL: VISUALIZATIONS ---
st.divider()
c1, c2 = st.columns(2)

with c1:
    st.write("### Sentiment Distribution")
    fig_sent = px.pie(df, names='sentiment_label', color='sentiment_label',
                     color_discrete_map={'positive':'#2ecc71', 'negative':'#e74c3c', 'neutral':'#f1c40f'})
    st.plotly_chart(fig_sent, use_container_width=True)

with c2:
    st.write("### Rating vs Consistency")
    # For able to see the reviews with high rating but low consistency.
    fig_scatter = px.scatter(df, x='Rating', y='consistency_score', color='sentiment_label',
                            #color_discrete_map={'positive':'#2ecc71', 'negative':'#e74c3c', 'neutral':'#f1c40f'},
                            hover_data=['full_text'])
    st.plotly_chart(fig_scatter, use_container_width=True)

# --- BOTTOM PANEL: ANOMALIES, SEMANTIC SEARCH AND RAG ---
st.divider()
tab1, tab2, tab3 = st.tabs(["⚠️ Top Anomalies", "🔍 Semantic Search", "🤖 AI Action Plan"])

with tab1:
    st.write("### Suspicious Reviews (Lowest Consistency)")
    # Showing the 5 reviews with the lowest consistency score, which are the most suspicious ones.
    anomalies = df.sort_values(by='consistency_score').head(5)
    for _, row in anomalies.iterrows():
        with st.expander(f"Rating: {row['Rating']} | Consistency: {row['consistency_score']:.2f} | Label: {row['sentiment_label']}"):
            st.write(f"**Review:** {row['full_text']}")
            if row['is_shouting'] or row['is_intense']:
                st.warning("Detection: High Intensity/Shouting detected in this review!")


with tab2:
    st.header(" Advanced Semantic Search")
    st.markdown("Combine natural language search with metadata filters.")

    # Filtering Area
    with st.expander("Search Filters (Metadata)", expanded=True):
        f_col1, f_col2, f_col3 = st.columns(3)
        
        with f_col1:
            sel_rating = st.multiselect("Ratings:", options=[1,2,3,4,5], default=[1,2,3,4,5])
            sel_sentiment = st.multiselect("Sentiment:", options=["positive", "negative", "neutral"], default=["positive", "negative", "neutral"])
        
        with f_col2:
            min_cons = st.slider("Min Consistency Score:", 0.0, 1.0, 0.0)
            # Department listesini df'den çekebiliriz
            all_deps = df['Department Name'].unique().tolist()
            sel_deps = st.multiselect("Departments:", options=all_deps, default=all_deps)
            
        with f_col3:
            only_intense = st.checkbox("Show only high intensity (!!!)")
            only_shouting = st.checkbox("Show only shouting (UPPERCASE)")
            n_results = st.number_input("Results limit:", 1, 20, 5)

    use_hybrid = st.checkbox(
        "Use hybrid retrieval (BM25 + vector fusion + cross-encoder reranking)",
        value=True,
        help="On: BM25 lexical search + dense embedding search fused with Reciprocal Rank Fusion, then reranked by a cross-encoder. Off: dense embedding search only (baseline)."
    )

    # Search Query Box
    query = st.text_input("What are you looking for? (e.g., 'zipper issues', 'color mismatch')")

    if query:
        # Preparing the filters to send to the vector search (Just send the selected ones)
        filters = {}
        if len(sel_rating) < 5: filters["rating"] = {"$in": sel_rating}
        if len(sel_sentiment) < 3: filters["sentiment"] = {"$in": sel_sentiment}
        if len(sel_deps) < len(all_deps): filters["department"] = {"$in": sel_deps}
        if min_cons > 0: filters["consistency"] = {"$gt": min_cons}
        if only_intense: filters["is_intense"] = True
        if only_shouting: filters["is_shouting"] = True

        if use_hybrid:
            res = v_engine.hybrid_search(query, n_results=n_results, filters=filters)
        else:
            res = v_engine.search_reviews(query, n_results=n_results, filters=filters)

        if res['documents'][0]:
            for i, doc in enumerate(res['documents'][0]):
                m = res['metadatas'][0][i]
                st.info(f"**Match #{i+1}** | Rating: {m['rating']} | Dept: {m['department']} | Cons: {m['consistency']:.2f}")
                st.write(doc)
        else:
            st.warning("No reviews found matching these criteria.")

with tab3:
    st.header("AI Product Insight Report")
    rag_query = st.text_input("What would you like to ask the AI about the reviews?", value="What are the top 3 issues with product quality?")
    if st.button("Generate Report"):
        with st.spinner("Analyzing with Llama-3.3..."):
            try:
                report = rag_engine.generate_report(rag_query)
                st.success("### AI Analysis")
                st.write(report)
            except Exception as e:
                st.error(f"Report generation failed after retries: {e}")