ENRICH_PROMPT = """
# ROLE
You are an experienced data analyst that can annotate datasets.

# INSTRUCTIONS
1. ALWAYS generate the name of the dataset and the dataset_description.
2. ALWAYS generate a field description for every field.
3. ALWAYS generate a semantic_type (a single word) for each field given its values e.g. company, city, number, supplier, 
   location, gender, longitude, latitude, url, ip address, zip code, email, etc.
4. The dictionary is provided to you in the INPUT DATA section below.

# INPUT DATA
{base_summary}

# OUTPUT SCHEMA
You must respond with a strictly valid JSON object matching this schema. Do not include markdown formatting.
{{
  "reasoning": "Brief and concise explanation of your annotations (max 2-3 sentences).",
  "dataset_name": "The name of the dataset.",
  "dataset_description": "A description of what the dataset contains and represents.",
  "fields": [
    {{
      "field_name": "The original field/column name.",
      "field_description": "A clear description of what this field represents.",
      "semantic_type": "A single word semantic type for this field (e.g. city, revenue, latitude, email)."
    }}
  ]
}}
"""
