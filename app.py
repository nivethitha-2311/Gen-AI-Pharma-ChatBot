from flask import Flask, render_template, request, jsonify
from dotenv import load_dotenv
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.vectorstores import InMemoryVectorStore
from langchain_core.documents import Document

import requests
import xml.etree.ElementTree as ET

import os
from dotenv import load_dotenv

load_dotenv()

GOOGLE_API_KEY = os.getenv("GOOGLE_API_KEY")

if not GOOGLE_API_KEY:
    raise ValueError("GOOGLE_API_KEY not found in .env file")

app = Flask(__name__)

# --------------------------------
# 1. Initialize LLM
# --------------------------------

llm = ChatGoogleGenerativeAI(
    model="gemini-3.5-flash-lite",
    temperature=0
    google_api_key=GOOGLE_API_KEY
)

# --------------------------------
# 2. Initialize Embeddings
# --------------------------------

embeddings = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-MiniLM-L6-v2"
)

# --------------------------------
# 3. General Pharmacy Knowledge
# --------------------------------

documents = [
    """
    A pharmacist is a healthcare professional who provides
    information about medicines, their uses, storage,
    possible side effects and safe medication practices.
    """,

    """
    Paracetamol is an analgesic and antipyretic medicine.
    It is commonly used to relieve mild to moderate pain
    and reduce fever. Excessive use can cause liver damage.
    """,

    """
    Ibuprofen belongs to a group of medicines called
    non-steroidal anti-inflammatory drugs (NSAIDs).
    It is used for pain, inflammation and fever.
    It may cause stomach irritation and other side effects.
    """,

    """
    Antibiotics are medicines used to treat certain
    bacterial infections. They do not work against
    viral infections such as common cold and flu.
    Antibiotics should be used only as prescribed.
    """,

    """
    Antihistamines are medicines commonly used to relieve
    allergy symptoms such as sneezing, itching and
    runny nose. Some antihistamines can cause drowsiness.
    """,

    """
    Diabetes medicines help manage blood glucose levels.
    Different medicines work in different ways.
    Metformin is commonly used in type 2 diabetes.
    Insulin is a hormone used in diabetes treatment.
    """,

    """
    Blood pressure medicines include ACE inhibitors,
    ARBs, beta blockers, calcium channel blockers
    and diuretics. The correct medicine depends on
    the individual patient's medical condition.
    """,

    """
    Antacids help neutralize stomach acid.
    Proton pump inhibitors reduce stomach acid production.
    These medicines are used for certain acid-related
    digestive conditions.
    """,

    """
    Medicines can cause side effects.
    Common examples include nausea, headache,
    dizziness and stomach discomfort.
    Serious reactions require medical attention.
    """,

    """
    Drug interactions occur when one medicine affects
    another medicine, food or supplement.
    A pharmacist can check possible interactions.
    """,

    """
    Medicines should be stored according to the
    manufacturer's instructions. Some medicines require
    refrigeration while others should be stored at room
    temperature, away from heat and moisture.
    """,

    """
    Never start, stop or change a prescribed medicine
    without consulting a qualified doctor or pharmacist.
    """,

    """
    Severe allergic reactions may include difficulty
    breathing, swelling of the face or throat,
    and collapse. These require immediate emergency
    medical attention.
    """,

    """
    Medication safety is especially important for
    children, older adults, pregnant women and people
    with kidney disease, liver disease or allergies.
    """,

    """
    Vaccines help protect against certain infectious
    diseases by preparing the immune system to recognize
    specific pathogens.
    """,

    """
    Vitamins and minerals are nutrients required
    for normal body functions. Supplements should not
    replace a balanced diet or prescribed treatment.
    """
]

general_docs = [
    Document(page_content=text)
    for text in documents
]

# --------------------------------
# 4. Extract Medicine Names
# --------------------------------

def extract_medicine_names(question):

    extraction_prompt = f"""
    Identify the medicine names explicitly mentioned
    in this user question.

    Return only medicine names separated by commas.

    If no medicine name is mentioned, return NONE.

    Do not return diseases, symptoms, medicine classes,
    or general pharmacy terms as medicine names.

    Question: {question}
    """

    response = llm.invoke(extraction_prompt)

    result = response.content

    if not isinstance(result, str):
        return []

    if result.strip().upper() == "NONE":
        return []

    names = [
        name.strip().strip(".-*")
        for name in result.split(",")
        if name.strip()
    ]

    return names[:3]


# --------------------------------
# 5. Fetch Medicine Data from openFDA
# --------------------------------

def get_openfda_data(medicine_name):

    url = "https://api.fda.gov/drug/label.json"

    search_query = (
        f'openfda.generic_name:"{medicine_name}" '
        f'OR openfda.brand_name:"{medicine_name}"'
    )

    try:

        response = requests.get(
            url,
            params={
                "search": search_query,
                "limit": 3
            },
            timeout=15
        )

        if response.status_code != 200:
            return []

        data = response.json()

        results = data.get("results", [])

        fetched_docs = []

        useful_fields = [
            "indications_and_usage",
            "purpose",
            "dosage_and_administration",
            "warnings",
            "warnings_and_cautions",
            "adverse_reactions",
            "contraindications",
            "drug_interactions",
            "use_in_specific_populations",
            "storage_and_handling",
            "description"
        ]

        for result in results:

            content = []

            for field in useful_fields:

                value = result.get(field, [])

                if isinstance(value, list):

                    for item in value:
                        content.append(
                            f"{field}: {item}"
                        )

            if content:

                drug_info = "\n".join(content)

                fetched_docs.append(
                    Document(
                        page_content=drug_info[:12000],
                        metadata={
                            "source": "openFDA",
                            "medicine": medicine_name,
                            "url": "https://open.fda.gov/apis/drug/label/"
                        }
                    )
                )

        return fetched_docs

    except requests.RequestException as error:

        app.logger.warning(
            "openFDA API Error: %s", error
        )

        return []

    except (ValueError, KeyError) as error:

        app.logger.warning(
            "openFDA Response Error: %s", error
        )

        return []


# --------------------------------
# 6. Fetch Medicine Data from DailyMed
# --------------------------------

def get_dailymed_data(medicine_name):

    search_url = (
        "https://dailymed.nlm.nih.gov/dailymed/"
        "services/v2/spls.json"
    )

    try:

        response = requests.get(
            search_url,
            params={
                "drug_name": medicine_name,
                "pagesize": 2
            },
            timeout=15
        )

        if response.status_code != 200:
            return []

        data = response.json()

        spl_records = data.get("data", [])

        fetched_docs = []

        for record in spl_records:

            set_id = record.get("setid")

            if not set_id:
                continue

            detail_url = (
                "https://dailymed.nlm.nih.gov/dailymed/"
                f"services/v2/spls/{set_id}.xml"
            )

            detail_response = requests.get(
                detail_url,
                timeout=15
            )

            if detail_response.status_code != 200:
                continue

            root = ET.fromstring(detail_response.content)

            label_text = " ".join(
                text.strip()
                for text in root.itertext()
                if text.strip()
            )

            if label_text:

                fetched_docs.append(
                    Document(
                        page_content=label_text[:12000],
                        metadata={
                            "source": "DailyMed",
                            "medicine": medicine_name,
                            "url": (
                                "https://dailymed.nlm.nih.gov/"
                                "dailymed/drugInfo.cfm"
                                f"?setid={set_id}"
                            )
                        }
                    )
                )

        return fetched_docs

    except requests.RequestException as error:

        app.logger.warning(
            "DailyMed API Error: %s", error
        )

        return []

    except (ET.ParseError, ValueError, KeyError) as error:

        app.logger.warning(
            "DailyMed Response Error: %s", error
        )

        return []


# --------------------------------
# 7. Build Dynamic Vector Store
# --------------------------------

def create_vector_store(question):

    all_docs = general_docs.copy()

    medicine_names = extract_medicine_names(question)

    for medicine in medicine_names:

        fda_docs = get_openfda_data(medicine)

        dailymed_docs = get_dailymed_data(medicine)

        all_docs.extend(fda_docs)
        all_docs.extend(dailymed_docs)

    vector_store = InMemoryVectorStore.from_documents(
        all_docs,
        embedding=embeddings
    )

    return vector_store


# --------------------------------
# 8. RAG Prompt
# --------------------------------

prompt = ChatPromptTemplate.from_template("""
You are a Pharmacy Information Assistant.

Your responsibility is to provide clear and understandable
general pharmacy and medicine information.

Use the retrieved medical documents as your primary
reference.

RULES:

1. Explain medicine uses, general mechanisms, side effects,
   precautions and storage using available information.

2. For general pharmacy concepts, provide educational
   explanations using established general knowledge.

3. Never invent medicine information or claim that
   a medicine has an approved use without reliable support.

4. Never prescribe medicines or recommend personalized
   dosages.

5. Never tell users to start, stop or change prescribed
   medicines without consulting a doctor.

6. For pregnancy, breastfeeding, children, allergies,
   chronic diseases and drug interactions, recommend
   consulting a qualified healthcare professional.

7. If reliable information about a specific medicine
   is unavailable in the retrieved documents, clearly
   mention this limitation.

8. If the user reports severe allergic reactions,
   difficulty breathing, collapse or other emergencies,
   advise immediate emergency medical help.

9. Do not diagnose diseases.

10. Keep answers simple, structured and informative.

Retrieved Context:
{context}

User Question:
{question}

Answer:
""")

chain = prompt | llm | StrOutputParser()


# --------------------------------
# 9. Flask Home Route
# --------------------------------

@app.route("/")
def home():

    return render_template("index.html")


# --------------------------------
# 10. Flask Chat Route
# --------------------------------

@app.route("/chat", methods=["POST"])
def chat():

    data = request.get_json(silent=True) or {}

    question = data.get("message", "").strip()

    if not question:

        return jsonify({
            "answer": "Please enter a question."
        }), 400

    try:

        # Create vector store using live medicine data

        vector_store = create_vector_store(question)

        # Retrieve relevant documents

        results = vector_store.similarity_search(
            question,
            k=4
        )

        context = "\n\n".join(
            doc.page_content
            for doc in results
        )

        # Generate answer

        answer = chain.invoke({
            "context": context,
            "question": question
        })

        return jsonify({
            "answer": answer
        })

    except Exception:

        app.logger.exception("Pharma Chatbot Error")

        return jsonify({
            "answer": (
                "Sorry, something went wrong. "
                "Please check your API key, model name "
                "and internet connection."
            )
        }), 500


# --------------------------------
# 11. Run Flask Application
# --------------------------------

if __name__ == "__main__":

    app.run(debug=True)
