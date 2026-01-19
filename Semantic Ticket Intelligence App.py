import streamlit as st
import pandas as pd
from snowflake.snowpark.context import get_active_session

# Get active Snowflake session
session = get_active_session()

st.set_page_config(
    page_title="Semantic Support Ticket Classifier",
    layout="centered"
)

st.title("🎫 Semantic Support Ticket Classification")
st.write(
    "This app uses **Snowflake Cortex embeddings** and **vector aggregate functions** "
    "to classify support tickets based on semantic similarity."
)

# Input text
ticket_text = st.text_area(
    "Enter the support ticket description",
    placeholder="e.g. My credit card was charged twice and the refund has not been processed yet",
    height=140
)

# Number of categories to show
top_k = st.slider(
    "Number of categories to display",
    min_value=1,
    max_value=5,
    value=4
)

if st.button("Classify Ticket"):
    if not ticket_text.strip():
        st.warning("Please enter a ticket description.")
    else:
        with st.spinner("Analyzing ticket semantics..."):
            query = f"""
            WITH NEW_TICKET AS (
                SELECT
                    SNOWFLAKE.CORTEX.EMBED_TEXT_768(
                        'e5-base-v2',
                        $$ {ticket_text} $$
                    ) AS NEW_EMBEDDING
            )
            SELECT
                c.ISSUE_CATEGORY,
                VECTOR_COSINE_SIMILARITY(
                    n.NEW_EMBEDDING,
                    c.CATEGORY_VECTOR
                ) AS SIMILARITY_SCORE
            FROM ISSUE_CATEGORY_VECTORS c
            CROSS JOIN NEW_TICKET n
            ORDER BY SIMILARITY_SCORE DESC
            LIMIT {top_k}
            """

            df = session.sql(query).to_pandas()

        st.success("Classification complete")

        # Display results
        st.subheader("🔍 Similarity Scores by Category")
        st.dataframe(
            df.style.format({"SIMILARITY_SCORE": "{:.4f}"}),
            use_container_width=True
        )

        # Highlight top category
        best_category = df.iloc[0]["ISSUE_CATEGORY"]
        best_score = df.iloc[0]["SIMILARITY_SCORE"]

        st.markdown(
            f"""
            ### ✅ Recommended Category  
            **{best_category}**  
            _Similarity score: {best_score:.4f}_
            """
        )

       