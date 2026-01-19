-- ---------------------------------------------------------
-- Create a dedicated database for vector and embedding demos
-- ---------------------------------------------------------

CREATE DATABASE IF NOT EXISTS VECTOR_ANALYTICS_DB;
USE DATABASE VECTOR_ANALYTICS_DB;
-- ---------------------------------------------------------
-- Load the support_tiekcts.csv before proceesing
-- This step generates embeddings for each support ticket 
-- converts raw ticket text into a 768-dimensional semantic vector using Snowflake Cortex.
-- ---------------------------------------------------------

CREATE OR REPLACE TABLE SUPPORT_TICKETS_EMBEDDINGS AS
SELECT
    TICKET_ID,
    ISSUE_CATEGORY,
    TICKET_TEXT,
    SNOWFLAKE.CORTEX.EMBED_TEXT_768(
        'e5-base-v2',
        TICKET_TEXT
    ) AS TICKET_EMBEDDING
FROM SUPPORT_TICKETS;

-- ---------------------------------------------------------
-- Inspect the embeddings table.
-- You will see raw text alongside vector representations.
-- ---------------------------------------------------------
SELECT * FROM SUPPORT_TICKETS_EMBEDDINGS;

-- ---------------------------------------------------------
--  Aggregate ticket-level embeddings by issue category
-- VECTOR_SUM performs an element-wise aggregation of vectors, producing a single semantic representation per category.
-- ---------------------------------------------------------

CREATE OR REPLACE TABLE ISSUE_CATEGORY_VECTORS AS
SELECT
    ISSUE_CATEGORY,
    VECTOR_SUM(TICKET_EMBEDDING) AS CATEGORY_VECTOR,
    COUNT(*) AS TICKET_COUNT
FROM SUPPORT_TICKETS_EMBEDDINGS
GROUP BY ISSUE_CATEGORY;

-- ---------------------------------------------------------
-- Inspect the category-level vectors
-- Each row now represents the collective intent of a category
-- ---------------------------------------------------------

SELECT * FROM ISSUE_CATEGORY_VECTORS;

-- ---------------------------------------------------------
--  Classify a new incoming support ticket
-- The new ticket is embedded using the same Cortex model and compared against category-level vectors using
-- cosine similarity.
-- ---------------------------------------------------------
WITH NEW_TICKET AS (
    SELECT
        SNOWFLAKE.CORTEX.EMBED_TEXT_768(
            'e5-base-v2',
            'Payment failed but amount was deducted'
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
ORDER BY SIMILARITY_SCORE DESC;

