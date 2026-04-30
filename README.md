**1. Introduction **
In this project, I have built a transformer-based English to Spanish translator using PyTorch. The 
main idea behind this project was to move from just training a model to actually making it usable 
like a real product. 
Instead of relying on any external APIs or pre-built translation tools, the model is trained from 
scratch on a bilingual dataset and is capable of generating Spanish translations for English 
sentences provided by the user. 
The goal here was not just accuracy, but also making sure the model can be loaded and used 
independently on another system, which makes it more practical and closer to a real-world 
application. 

**2. System Requirements **
To run this translator, the following are required: 
• Python 3.x 
• PyTorch 
• NumPy 
No internet connection or external APIs are required to run the model. 

**3. File Structure **
The project should be organized in the following way: 
• Inference project 3.py (main file to run translation) 
• models/transIator_checkpoint.pt (trained model file) 
Both files should be present in the correct folder structure for the program to run properly. 

**4. How to Run the Program **
To use the translator, follow these steps: 
1. Open a terminal or command prompt 
2. Navigate to the project folder 
3. Run the following command: 
4. Enter an English sentence when prompted 
5. The model will generate the Spanish translation 
6. Type quit to exit the program 
The program runs in a loop and allows multiple inputs until the user exits. 

**5. Analysis **
The model is able to generate meaningful translations for short and commonly used sentences. It 
demonstrates that the transformer architecture can successfully learn relationships between two 
languages using sequence-to-sequence learning. 
Some key observations: 
The model performs well on simple and short sentences 
It is able to capture basic sentence structure and meaning 
Outputs are coherent but may not always be perfectly accurate 
Overall, the system works as expected for a basic translation task. 

**6. Limitations **
There are a few limitations observed in the model: 
• Performance decreases for long or complex sentences 
• Some translations may not be grammatically perfect 
• The model is limited by training data size and training time 
These limitations are expected given the scope of the project. 

**7. Important Notes **
• It is recommended to input one sentence at a time 
• The model works best with short and simple sentences 
• No external tools or APIs are used 
• The model is already trained and ready for use 

**8. Conclusion **
This project successfully demonstrates the use of a transformer model for language translation. 
More importantly, it shows how a trained model can be deployed and used independently, which 
is an important step beyond just model training. 
Even though the model has some limitations, it effectively performs the task of translating English 
sentences into Spanish and serves as a solid foundation for more advanced improvements in the 
future.
