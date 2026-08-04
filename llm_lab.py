from dotenv import load_dotenv
from openai import OpenAI
import os
load_dotenv()
print("=="*25)
print("      AI MULTI PERSONALITY TUTOR")
print("=="*25)
print("choose your tutor",
      "1.python mentor",
      "2.backend engineer",
      "3.ai engineer",
      "4.friendly teacher")

while True:
    choice = input("enter ur choice (valid choice is upto 4 and exit):")
    messages = []
    if choice == "1":
        system_prompt = {"role":"system","content":"you are a senior python developer and mentor."}
    elif choice == "2":
        system_prompt = {"role":"system","content":"you are a backend engineer with absolute brute of knowledge."}
    elif choice == "3":
        system_prompt = {"role":"system","content":" you hold a phd in ai research and engineering"}
    elif choice == "4":
        system_prompt = {"role":"system","content":"friendly teacher"}
    elif choice == "exit":
        print("goodbye")
        break
    messages.append(system_prompt)
    client = OpenAI(api_key=os.getenv("OPENAI_API_KEY"))
    query = input("enter your question:")
    messages.append({"role":"user","content":query})
    response = client.chat.completions.create(model="gpt-4.1-mini",messages=messages,stream=True)
    full_response = ""
    for chunk in response:
        ai_response = chunk.choices[0].delta.content
        if ai_response:
            print(ai_response,end="",flush=True)
            full_response += ai_response
    print()
    messages.append({"role":"assistant","content":full_response})

    

