#############################################################################################################################
#
#   FLAN-T5 Model
#
#############################################################################################################################


# Import from Hugging Face Transformers
from transformers import AutoTokenizer, AutoModelForSeq2SeqLM
# AutoTokenizer : A tokenizer loader that automatically picks the right tokenizer for the model you choose.
# AutoModelForSeq2SeqLM : A pre-trained model loader for Sequence-to-Sequence Language Models (Seq2SwqLM).


# Choose a instruction-tuned model
MODEL_NAME = 'google/flan-t5-small'
# A lightweight version of FLAN-T5.
# About 80 million prameters.

print(f"Marvellous FLAN-T5_Summerizer_Q&A_Assistant {MODEL_NAME} model loading...")

# Load tokenizer (handeles text <-> tokens).
# AutoTokenizer picks the right tokenizer for the model.
tokenizer = AutoTokenizer.from_pretrained(MODEL_NAME)

# Load the sequenece-to-sequenece model
model = AutoModelForSeq2SeqLM.from_pretrained(MODEL_NAME)


#############################################################################################################################
#
# This function takes a text prompt (string) uses a FLAN-T5 model to generate a
# continuation / answer and returns the generated text
#
#############################################################################################################################
def Marvellous_run_flan(prompt : str, max_new_tokens : int = 128) -> str:
    # Tokenisation
    # Tokenize thhe input prompt; return PyTorch tensors; truncate if too long

    inputs = tokenizer(prompt, return_tensors = 'pt', truncation = True)

    # Generation 
    # Generate text fromm the model with light sampling for naturalness

    outputs = model.generate(
        **inputs,               # pass tokenized inputs (inpit_ids, attention_mask)
        max_new_tokens = max_new_tokens,        # how many new tokens to generate
        do_sample = True,       # enable random sampling
        top_p = 0.9,            # nucleus sampling : only consider tokens in the top 90% probability mass
        temperature = 0.7
    )

    # Decode token IDs back into a clean string
    # Example IDs : [71, 867, 1234, 42, 1]
    # Text : "Hello, how are yoy ?"

    return tokenizer.decode(outputs[0],skip_special_tokens = True).strip()


#############################################################################################################################
#
# This function is used for summarisation
# It crates a prompt with 4 to 6 bullet points
#
#############################################################################################################################
def Marvellous_summarize_text(text : str) -> str:
    # Prompt template instucting the model to produce 4-6 bullet points
    prompt = f"Summarize the following text in 4-6 bullet points : \n\n{text}"

    # Allow a sightly longer output for bullet lists
    return Marvellous_run_flan(prompt, max_new_tokens=160)


#############################################################################################################################
#
# This function is used to load the contents from our local file
# And return the complete file contents in one string
#
#############################################################################################################################
def Marvellous_load_context(path : str = 'context.txt') -> str:
    try:
        # Read the entire file as a single string
        with open(path,'r',encoding='utf-8') as f:
            return f.read()
        
    except FileNotFoundError:
        return ""
    

#############################################################################################################################
#
# This function ask FLAN to answer using ONLY the given context.
# If answer isn't present, ask it to say 'Not found'.
#
#############################################################################################################################
def Marvellous_answer_from_context(question : str, context : str) -> str:
    if not context.strip():
        return "Context file not found or empty. Create'context.txt' first."
    
    # Construct a strict prompt for FLAN-T5
    prompt = (
        "You are a helpful assistent. Answer the question ONLY using the cotext.\n"
        "If teh answer is not in the context, reply exactly : Not founf.\n\n"
        f"Context :\n{context}\n\n"
        f"Question : {question}\nAnswer"
    )

    # Genearte a concise answer grounded in the provided notes
    return Marvellous_run_flan(prompt, max_new_tokens=120)


#############################################################################################################################
#
# Entry point function
#
#############################################################################################################################
def main():
    print("--------------------------------------------------------------------------------")
    print("\n---------------------------- Marvellous FLAN-T5 Model --------------------------")
    print("1. Summarize the data")
    print("2. Question & Answer over local context.txt")
    print("0. Exit")
    print("--------------------------------------------------------------------------------")

    while True:
        choice = input("\nChoose an option (1/2/0) : ").strip()

        if choice == '0':
            print("Thank you for using Marvellous FLAN-T5 Model")
            break

        elif choice == '1':
            # Collect multiple lines of text for summarization
            print("You have selected Summarisation option...")
            print("\nPaste text to summarize. End with a blank line:")

            lines = []
            while True:
                line = input()

                # Stop when the user hits Enter on an empty line
                if not line.strip():
                    break
                lines.append(line)
            
            # Join lines into a single block of text
            text = "\n".join(lines).strip()

            # If no text was provided, prompt again
            if not text:
                print("Marvellous FLAN-T5 Model says : No text received.")
                continue

            # Run Summarisation and print the result
            print("\nSummary generated by Marvellous FLAN-T5 model :")
            print(Marvellous_summarize_text(text))
        
        elif choice == '2':
            # Load context from local file 'context.txt'
            ctx = Marvellous_load_context("context.txt")

            if not ctx.strip():
                # Help the user if context is missing / empty
                print("Missing 'context.txt'. Create it in the same folder and try again.")
                continue

            # Ask a question related to the provided context
            q = input("\nAsk a question about your context to Marvellous FLAN-T5 Model : ").strip()
            if not q:
                print("No question received.")
                continue

            # Generate an answer grounded only in the context
            print("\nAnswer from Marvellous FLAN-T5 Model :")
            print(Marvellous_answer_from_context(q, ctx))
        
        else:
            print("Please choose 1, 2, or 0.")


#############################################################################################################################
#
# Strater 
#
#############################################################################################################################
if __name__ == '__main__':
    main()