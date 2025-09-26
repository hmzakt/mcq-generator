import os
import json
import traceback
import pandas as pd
import re
from dotenv import load_dotenv
from src.mcq_generator.utils import read_file,get_table_data
import streamlit as st
from langchain.llms import HuggingFacePipeline
from langchain.prompts import PromptTemplate
from langchain.chains import LLMChain, SequentialChain
from transformers import AutoTokenizer, AutoModelForCausalLM, pipeline

with open('./Response.json','r') as file:
    RESPONSE_JSON = json.load(file)

CLEAN_TEMPLATE = """
Text:{text}
You are an expert MCQ maker. Given the above text, it is your job to \
create a quiz  of {number} multiple choice questions for {subject} students in {tone} tone. 
Make sure the questions are not repeated and check all the questions to be conforming the text as well.
Make sure to format your response like  RESPONSE_JSON below  and use it as a guide. \
Ensure to make {number} MCQs
### RESPONSE_JSON
{response_json}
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

def extract_mcq_from_response(response_text):
    """Extract MCQ data from the response text format"""
    questions = {}
    
    # Split by ### to get individual question blocks
    sections = response_text.split('###')
    
    question_num = 1
    for section in sections:
        section = section.strip()
        if not section:
            continue
            
        # Skip the initial text part
        if section.startswith('Text:'):
            continue
            
        # Extract question and options
        lines = [line.strip() for line in section.split('\n') if line.strip()]
        
        if len(lines) < 2:  # Need at least question and one option
            continue
            
        # First non-empty line is the question
        mcq = lines[0]
        
        options = {}
        correct = ""
        
        # Process remaining lines for options
        for line in lines[1:]:
            # Match option patterns like "A. text" or "A) text"
            opt_match = re.match(r'^([A-D])[.)]\s*(.+)', line)
            if opt_match:
                opt_letter = opt_match.group(1).lower()
                opt_text = opt_match.group(2).strip()
                options[opt_letter] = opt_text
            # Check for correct answer indication (though not visible in current format)
            elif 'correct' in line.lower() or 'answer' in line.lower():
                answer_match = re.search(r'([A-D])', line)
                if answer_match:
                    correct = answer_match.group(1).lower()
        
        # Only add if we have a question and at least 2 options
        if mcq and len(options) >= 2:
            questions[str(question_num)] = {
                "mcq": mcq,
                "options": options,
                "correct": correct  # This might be empty if not specified
            }
            question_num += 1
    
    return questions




st.title("MCQs generator application with langchain and hugging-face")

with st.form("user_inputs"):
    #file upload
    uploaded_files = st.file_uploader("Upload a PDF or text file")
    
    #input fields
    mcq_count = st.number_input("No of MCQs", min_value=1, max_value=5, value=3)
    
    #subject
    subject = st.text_input("Insert Subject", max_chars=20, placeholder="Computer Science")
    
    #Quiz tone
    tone = st.text_input("Complexity level of questions", max_chars=20, placeholder="simple")
    
    #add button
    button = st.form_submit_button("Create MCQs")
    
    if button and uploaded_files is not None and mcq_count and subject and tone:
        with st.spinner("Generating MCQs..."):
            try:
                # Read the uploaded file
                text = read_file(uploaded_files)
                
                # Clean up the text
                text = " ".join(text.split())
                
                # Create prompt templates
                quiz_generation_prompt = PromptTemplate(
                    input_variables=["text", "number", "subject", "tone", "response_json"],
                    template=CLEAN_TEMPLATE
                )
                
                quiz_evaluation_prompt = PromptTemplate(
                    input_variables=["subject", "quiz"],
                    template=EVALUATION_TEMPLATE
                )
                
                # Create individual chains
                quiz_generation_chain = LLMChain(
                    llm=st.session_state.llm, 
                    prompt=quiz_generation_prompt, 
                    output_key="quiz", 
                    verbose=True
                )
                
                quiz_evaluation_chain = LLMChain(
                    llm=st.session_state.llm, 
                    prompt=quiz_evaluation_prompt, 
                    output_key="review", 
                    verbose=True
                )
                
                # Create sequential chain
                sequential_chain = SequentialChain(
                    chains=[quiz_generation_chain, quiz_evaluation_chain], 
                    input_variables=["text", "number", "subject", "tone", "response_json"], 
                    output_variables=["quiz", "review"], 
                    verbose=True
                )
                
                # Generate MCQs
                response = sequential_chain({
                    "text": text,
                    "number": mcq_count,
                    "subject": subject,
                    "tone": tone,
                    "response_json": RESPONSE_JSON
                })
                
                # Extract MCQs from response
                quiz_text = response["quiz"]
                quiz_data = extract_mcq_from_response(quiz_text)
                
                if quiz_data:
                    # Create table data for display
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

                    
                    st.success(f"✅ Successfully generated {len(quiz_data)} MCQs!")
                    
                    # Display the MCQs table
                    st.subheader("Generated MCQs")
                    st.dataframe(quiz_df, use_container_width=True)
                    
                    # Provide download button
                    csv = quiz_df.to_csv(index=False)
                    st.download_button(
                        label="Download MCQs as CSV",
                        data=csv,
                        file_name=f"{subject.lower().replace(' ', '_')}_mcqs.csv",
                        mime="text/csv"
                    )
                    
                    # Display evaluation if available
                    if "review" in response and response["review"]:
                        st.subheader("Quiz Evaluation")
                        st.write(response["review"])
                
                else:
                    st.error("Failed to extract MCQs from the generated response. Please try again.")
                    
            except Exception as e:
                st.error("An error occurred while generating MCQs.")
                st.error(f"Error details: {str(e)}")
                with st.expander("Full error details"):
                    st.write(traceback.format_exc())
    
    elif button:
        st.warning("⚠️ Please fill in all fields and upload a file to generate MCQs.")

# Add some usage instructions
st.sidebar.markdown("## How to Use")
st.sidebar.markdown("""
1. **Upload a file**: Choose a PDF or text file containing the content for MCQ generation
2. **Set parameters**: 
   - Number of MCQs (1-5)
   - Subject area
   - Complexity level (simple, moderate, complex)
3. **Generate**: Click 'Create MCQs' to generate questions
4. **Download**: Save the results as CSV for later use
5. The app uses Qwen/Qwen3-0.6B. It might take some time...
""")

st.sidebar.markdown("## Supported Formats")
st.sidebar.markdown("- PDF files (.pdf)")
st.sidebar.markdown("- Text files (.txt)")