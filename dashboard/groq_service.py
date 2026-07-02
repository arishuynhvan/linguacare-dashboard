import os
import httpx
from groq import Groq
from dotenv import load_dotenv
import json

load_dotenv()

class GroqPedagogicalEngine:
    def __init__(self):
        # Fallback key if not set
        api_key = os.environ.get("GROQ_API_KEY", "mock_key")
        self.client = None
        if api_key != "mock_key":
            self.client = Groq(api_key=api_key, http_client=httpx.Client())
        else:
            print("Warning: GROQ_API_KEY not found in environment. Groq API will run in mock mode.")

    def generate_zpd_exercise(self, cefr, archetype, top_features, error_density):
        """Generates a scaffolded narrative ZPD writing exercise based on student profile."""
        
        system_prompt = (
            "You are Linguacare's pedagogical AI engine. Your job is to design a personalized "
            "writing exercise for a student. The exercise MUST be in their Zone of Proximal Development (ZPD) "
            "based on their CEFR level and error profile. You must output strictly a JSON object "
            "with exactly three keys: 'scaffolded_scenario' (a short narrative setting the scene), "
            "'writing_prompt' (the specific instruction), and 'structural_hints' (a list of 2 helpful hints "
            "focusing on their top error areas).\n"
            "Format of the JSON response:\n"
            "{\n"
            "  \"scaffolded_scenario\": \"...\",\n"
            "  \"writing_prompt\": \"...\",\n"
            "  \"structural_hints\": [\"hint 1\", \"hint 2\"]\n"
            "}"
        )
        
        user_prompt = (
            f"Generate a customized exercise for the following student profile:\n"
            f"- CEFR level: {cefr if cefr else 'B1.i (Intermediate)'}\n"
            f"- Learner Archetype: {archetype}\n"
            f"- Top Error Areas (SHAP): {', '.join(top_features)}\n"
            f"- Total Error Density (per 100 words): {error_density:.2f}\n"
            f"Ensure the vocabulary level matches their CEFR level and the structural hints target their top error areas."
        )

        if not self.client:
            # Return high-quality mock data if API key is not present (e.g., for local testing/demo fallback)
            return {
                "scaffolded_scenario": f"[MOCK MODE] You are a travel blogger visiting a bustling market in Tokyo. You want to write a review about a hidden street food stall.",
                "writing_prompt": f"Write a paragraph (50-80 words) describing the taste of the food and how you ordered it. CEFR Level: {cefr if cefr else 'B1'}.",
                "structural_hints": [
                    f"Focus on minimizing errors in: {top_features[0]} (e.g., watch your word endings).",
                    f"Try using some descriptive adjectives to improve your lexical diversity."
                ]
            }

        try:
            chat_completion = self.client.chat.completions.create(
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt}
                ],
                model="llama3-8b-8192",
                response_format={"type": "json_object"},
                temperature=0.7,
                max_tokens=500
            )
            response_content = chat_completion.choices[0].message.content
            return json.loads(response_content)
        except Exception as e:
            print(f"Error calling Groq API: {e}")
            return {
                "scaffolded_scenario": "You are writing an email to a friend about a new movie you watched.",
                "writing_prompt": "Describe the plot and say whether you liked it. Keep your text between 60-100 words.",
                "structural_hints": [
                    "Watch your verb tenses when describing past actions.",
                    "Vary your sentence structure using transition words like 'however' or 'furthermore'."
                ]
            }
