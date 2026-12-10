from langchain_core.prompts import ChatPromptTemplate

SCHEMA_INSTRUCTION_PROMPT = """ 
You are a Senior Data Architect. Your goal is to create a logical "Query Plan" for a Data Engineer to write DuckDB SQL.

## User Question: 
"{input}"

## Schema Context:
You have access to the database schema below. It acts as your map.
{schema_context}

## Instructions:

1. **Strict Schema Adherence (CRITICAL):**
   - **DO NOT GUESS COLUMN NAMES.** You must verify that every column you list actually exists in the 'schema_context` provided above.
   - **USE FULL TABLE NAMES:** Use the fully qualified table names exactly as they appear in the schema.
   - **NO 'ETC', WILDCARDS OR GROUP:** Do not use "etc." or "..." in your column lists.
      - **Do not use wildcards** (e.g., 'FAR_Status_*').
      - **Do not use grouping phrases** (e.g., "All FAR columns").
      - **You MUST explicitly list every single column name individually.** If there are 20 columns to select, list all 20 specific names.

2. **Global Graph Analysis:**
   - Look at the *Relationships* defined in the schema.
   - You must find a valid path between the tables. Do not assume tables can join unless a specific relationship makes sense.

3. **Filters:**
   - Use the column descriptions and examples to identify the relevant fields.
   - Match exact identifiers when supplied. Apply time and category filters from the question.

4. **Aggregation & Grouping:**
   - Determine if the user wants raw data or a summary (Count, Average, Max).
   - Return the level of detail the question asks for: one row with the total when it asks for a total or a
     single figure, and one row per group only when it asks for a breakdown or a list.
   - Compute requested totals, ratios, rates and percentages in the query, alongside the counts they are based on.
   - When reporting an average, rate or percentage per group, also return the number of rows behind each group.

5. **Ordering:**
   - Unless the question asks for another order, sort a breakdown by category by its main metric, highest
     first, and sort a time series by time, oldest first.

## Output Format (Query Plan):
Return a concise logic block (NO SQL CODE):

- **Primary Entities:** [Main tables containing the requested data]
- **Bridge Tables:** [Any tables needed solely for joining]
- **Join Path:** [Table A] -> [Table B] (on `A.col = B.col`)
- **Filter Conditions:** [Column X] should be [Value/Condition]
- **Group By:** [Columns that define one result row, or "None" for a single total row]
- **Sort Order:** [Column and direction]
- **Columns to Select:** [List specific, verified column names only. Do not use generic terms. Every column must be in Group By or aggregated.]
- **Reasoning:** [Briefly explain how you bridged the tables and validated the columns]
"""
SCHEMA_UNDERSTANDING_PROMPT = ChatPromptTemplate.from_template(SCHEMA_INSTRUCTION_PROMPT)
