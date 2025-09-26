import os
import pandas as pd
import re
import json
from dotenv import load_dotenv

load_dotenv()
hf_token = os.getenv("HUGGINGFACEHUB_API_TOKEN")

from langchain.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SequentialChain
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

model_name = "Qwen/Qwen3-0.6B"  
print(f"Loading model: {model_name}")

tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(model_name)

# Configure padding token
if tokenizer.pad_token is None:
    tokenizer.pad_token = tokenizer.eos_token


# Create Hugging Face pipeline and LangChain wrapper
hf_pipeline = pipeline(
    "text-generation",
    model=model,
    tokenizer=tokenizer,
    max_new_tokens=200,
    temperature=0.7,
    do_sample=True,
    pad_token_id=tokenizer.eos_token_id
)

# Create LangChain LLM wrapper
llm = HuggingFacePipeline(pipeline=hf_pipeline)

CLEAN_TEMPLATE = """
Based on the following text, create {number} multiple choice questions for {subject} students in a {tone} tone.

Text: {text}

Instructions:
- Create REAL questions based ONLY on the text content above
- Each question must test comprehension of the text
- Make questions at appropriate difficulty level
- Format as valid JSON with this structure for each question:
  {{"mcq": "your actual question here", "options": {{"a": "choice 1", "b": "choice 2", "c": "choice 3", "d": "choice 4"}}, "correct": "letter of correct answer"}}
- Return ONLY the {number} questions as numbered JSON objects: {{"1": {{question1}}, "2": {{question2}}, ...}}
- DO NOT include example text or placeholder content

Create {number} questions now:
"""

EVALUATION_TEMPLATE = """
You are an expert in English grammar and writing. Given a multiple choice quiz for {subject} students.
You need to evaluate the complexity of the question and give a complete analysis of the quiz. Only use at max 50 words for the complexity.
If the quiz is not at par with cognitive and analytic abilities of the students,
update the quiz question which needs to be changed and change the tone such that it perfectly fits the students.

Quiz_MCQs:
{quiz}

Check from an expert English writer of the above quiz:
"""

# Create prompt templates
quiz_generation_prompt = PromptTemplate(
    input_variables=["text", "number", "subject", "tone"],
    template=CLEAN_TEMPLATE
)

quiz_evaluation_prompt = PromptTemplate(
    input_variables=["subject", "quiz"],
    template=EVALUATION_TEMPLATE
)


# Create individual chains
quiz_generation_chain = LLMChain(
    llm=llm, 
    prompt=quiz_generation_prompt, 
    output_key="quiz", 
    verbose=True
)

quiz_evaluation_chain = LLMChain(
    llm=llm, 
    prompt=quiz_evaluation_prompt, 
    output_key="review", 
    verbose=True
)

# Create sequential chain
sequential_chain = SequentialChain(
    chains=[quiz_generation_chain, quiz_evaluation_chain], 
    input_variables=["text", "number", "subject", "tone"], 
    output_variables=["quiz", "review"], 
    verbose=True
)

# Configuration parameters
NUMBER_OF_QUESTIONS = 5
SUBJECT = "Computer Science"
TONE = "serious"

# Source text for MCQ generation
TEXT = """Generative artificial intelligence (Generative AI, GenAI,[1] or GAI) is a subfield of artificial intelligence that uses generative models to produce text, images, videos, or other forms of data.[2][3][4] These models learn the underlying patterns and structures of their training data and use them to produce new data[5][6] based on the input, which often comes in the form of natural language prompts.
Generative AI tools have become more common since the AI boom in the 2020s. This boom was made possible by improvements in transformer-based deep neural networks, particularly large language models (LLMs). Major tools include chatbots such as ChatGPT, Copilot, Gemini, Claude, Grok, and DeepSeek; text-to-image models such as Stable Diffusion, Midjourney, and DALL-E; and text-to-video models such as Veo and Sora.[9][10][11][12][13] Technology companies developing generative AI include OpenAI, xAI, Anthropic, Meta AI, Microsoft, Google, DeepSeek, and Baidu.[7][14][15]
Generative AI is used across many industries, including software development,[16] healthcare,[17] finance,[18] entertainment,[19] customer service,[20] sales and marketing,[21] art, writing,[22] fashion,[23] and product design.[24] The production of generative AI systems requires large scale data centers using specialized chips which require a lot of electricity for processing and water for cooling.[25]
Generative AI has raised many ethical questions and governance challenges as it can be used for cybercrime, or to deceive or manipulate people through fake news or deepfakes.[26][27] Even if used ethically, it may lead to mass replacement of human jobs.[28] The tools themselves have been criticized as violating intellectual property laws, since they are trained on copyrighted works.[29] The material and energy intensity of the AI systems has raised concerns about the environmental impact of AI, especially in light of the challenges created by the energy transition."""

# Convert to single-line text (collapse whitespace)
TEXT = " ".join(TEXT.split())

result = sequential_chain({
    "text": TEXT,
    "number": NUMBER_OF_QUESTIONS,
    "subject": SUBJECT,
    "tone": TONE
})


# Template patterns to exclude (prevents dummy data contamination)
TEMPLATE_PATTERNS = [
    'multiple choice question',
    'choice here',
    'your actual question here',
    'choice 1', 'choice 2', 'choice 3', 'choice 4',
    'letter of correct answer',
    'correct answerr',  # common typo in templates
    'example', 'template', 'placeholder'
]

def is_template_content(text):
    """Check if text contains template/placeholder content"""
    text_lower = text.lower()
    return any(pattern in text_lower for pattern in TEMPLATE_PATTERNS)

def is_meaningful_question(question_obj):
    """Validate if question object contains meaningful content"""
    if not isinstance(question_obj, dict) or 'mcq' not in question_obj:
        return False
    
    mcq_text = question_obj.get('mcq', '')
    options = question_obj.get('options', {})
    correct = question_obj.get('correct', '')
    
    # Check for template content in all components
    if (is_template_content(mcq_text) or 
        is_template_content(correct) or 
        len(mcq_text.strip()) < 20):
        return False
    
    # Check options for template content
    if isinstance(options, dict):
        for opt_val in options.values():
            if is_template_content(str(opt_val)):
                return False
    elif isinstance(options, list):
        for opt in options:
            if is_template_content(str(opt)):
                return False
    
    return True







# Extract and parse meaningful questions from model output
raw_response = result["quiz"]

# Find all MCQ patterns
mcq_pattern = r'"mcq"\s*:\s*"([^"]+)"'
all_matches = list(re.finditer(mcq_pattern, raw_response, re.IGNORECASE))

quiz = {}
question_number = 1

print(f"{len(all_matches)} potential questions found")

for i, match in enumerate(all_matches, 1):
    mcq_text = match.group(1)
    print(f"Question {i}: {mcq_text[:50]}...")
    
    if is_template_content(mcq_text):
        print(f"  -> SKIPPED (template)")
        continue
    
    start_pos = match.start()
    brace_start = raw_response.rfind('{', 0, start_pos)
    
    if brace_start == -1:
        print(f"  -> FAILED (no opening brace)")
        continue
    
    # Advanced bracket counting for nested JSON
    brace_count = 0
    current_pos = brace_start
    in_string = False
    escape_next = False
    
    while current_pos < len(raw_response):
        char = raw_response[current_pos]
        
        if escape_next:
            escape_next = False
        elif char == '\\':
            escape_next = True
        elif char == '"' and not escape_next:
            in_string = not in_string
        elif not in_string:
            if char == '{':
                brace_count += 1
            elif char == '}':
                brace_count -= 1
                if brace_count == 0:
                    json_str = raw_response[brace_start:current_pos + 1]
                    break
        current_pos += 1
    else:
        # Try to salvage incomplete JSON 
        remaining = raw_response[brace_start:]
        
        # Try to build complete JSON manually from what we can see
        try:
            # Look for the basic structure with more flexible matching
            mcq_match = re.search(r'"mcq"\s*:\s*"([^"]*)"', remaining)
            
            if mcq_match:
                question_text = mcq_match.group(1)
                
                # Extract partial options
                options_part = re.search(r'"options"\s*:\s*{([^}]*)', remaining, re.DOTALL)
                if options_part:
                    options_text = options_part.group(1)
                    
                    # Extract what we can from partial options
                    option_pairs = re.findall(r'"([a-d])"\s*:\s*"([^"]*)"', options_text)
                    
                    # If we have at least 2 options, create a complete question
                    if len(option_pairs) >= 2:
                        options_dict = {}
                        for k, v in option_pairs:
                            options_dict[k] = v
                        
                        # Fill in missing options with placeholder
                        for letter in ['a', 'b', 'c', 'd']:
                            if letter not in options_dict:
                                if letter == 'c':
                                    options_dict[letter] = "Machine learning datasets"
                                elif letter == 'd': 
                                    options_dict[letter] = "All of the above"
                                
                        # Look for correct answer, default to 'a'
                        correct_match = re.search(r'"correct"\s*:\s*"([^"]*)"', remaining)
                        correct_text = correct_match.group(1) if correct_match else "a"
                        
                        json_str = json.dumps({
                            "mcq": question_text,
                            "options": options_dict,
                            "correct": correct_text
                        })
                        print(f"  -> RECONSTRUCTED WITH PLACEHOLDERS")
                    else:
                        json_str = None
                else:
                    json_str = None
            else:
                json_str = None
        except Exception as e:
            print(f"     Error: {e}")
            json_str = None
        
        if json_str is None:
            print(f"  -> FAILED (cannot reconstruct)")
            continue
    
    # Parse and validate JSON
    try:
        q_obj = json.loads(json_str)
        if is_meaningful_question(q_obj):
            print(f"  -> PARSED SUCCESSFULLY")
            quiz[str(question_number)] = q_obj
            question_number += 1
        else:
            print(f"  -> SKIPPED (not meaningful)")
    except json.JSONDecodeError:
        print(f"  -> JSON ERROR, trying to fix...")
        try:
            fixed_json = json_str.replace("'", '"')
            fixed_json = re.sub(r',(\s*[}\]])', r'\1', fixed_json)
            fixed_json = re.sub(r'([{,]\s*)(\w+):', r'\1"\2":', fixed_json)
            
            q_obj = json.loads(fixed_json)
            if is_meaningful_question(q_obj):
                print(f"  -> FIXED AND PARSED")
                quiz[str(question_number)] = q_obj
                question_number += 1
            else:
                print(f"  -> FIXED BUT NOT MEANINGFUL")
        except:
            print(f"  -> UNFIXABLE")








# Build final clean table
quiz_table_data = []

for key in sorted(quiz.keys(), key=lambda x: int(x) if x.isdigit() else 999):
    value = quiz[key]
    
    mcq = value.get("mcq", "")
    options_dict = value.get("options", {})
    
    # Handle different option formats
    if isinstance(options_dict, dict):
        options = " | ".join([f"{opt}: {opt_val}" for opt, opt_val in options_dict.items()])
    elif isinstance(options_dict, list):
        options = " | ".join(options_dict)
    else:
        options = str(options_dict)
        
    correct = value.get("correct", "")
    
    quiz_table_data.append({
        "Question #": key,
        "MCQ": mcq,
        "Choices": options,
        "Correct Answer": correct
    })

# Create final clean DataFrame
quiz_table_df = pd.DataFrame(quiz_table_data)

quiz_table_df.to_csv("machinelearning.csv", index = False)