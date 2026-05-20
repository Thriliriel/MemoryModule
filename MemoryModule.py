import os
import json
from datetime import datetime
from sentence_transformers import SentenceTransformer
import numpy as np

class MemoryModule:
    def __init__(self, agentId):
        self.agentId = agentId
        self.decay_factor = 0.995 # for memory recency
        self.memoryDir = "memory/"
        # Load a lightweight, fast model (all-MiniLM-L6-v2 is a great balance)
        # using all-mpnet-base-v2 for 768 size embeddings
        self.model = SentenceTransformer('all-mpnet-base-v2')

        #loads the next id to be used
        self.load_id_control()
        print(self.nextId)

    def load_id_control(self):
        file = open("idControl.txt", "r")
        self.nextId = int(file.readline())
        file.close()

    def save_id_control(self):
        file = open("idControl.txt", "w")
        file.write(str(self.nextId))
        file.close()

    def update_next_id(self):
        self.nextId += 1
        self.save_id_control()

    def save_to_json(self, key, data, filename):
        #loads memory first
        savedMemory = self.load_from_json(filename)

        # Logic: If key exists, append to the list. If not, create a new list.
        if key in savedMemory:
            # Ensure the existing data is a list before appending
            if isinstance(savedMemory[key], list):
                savedMemory[key].append(data)
            else:
                # If it was a single object before, convert it to a list
                savedMemory[key] = [savedMemory[key], data]
        else:
            savedMemory[key] = [data]

        """
        Saves a dictionary to a JSON file. 
        Creates the file if it doesn't exist.
        """
        try:
            with open(filename, 'w', encoding='utf-8') as f:
                json.dump(savedMemory, f, ensure_ascii=False, indent=4)
            print(f"Data successfully saved to {filename}")
        except Exception as e:
            print(f"An error occurred while saving: {e}")

    def load_from_json(self, filename):
        """
        Loads data from a JSON file. 
        Returns an empty dictionary if the file is not found.
        """
        if not os.path.exists(filename):
            print(f"File {filename} not found. Returning empty dictionary.")
            return {}
    
        try:
            with open(filename, 'r', encoding='utf-8') as f:
                return json.load(f)
        except Exception as e:
            print(f"An error occurred while loading: {e}")
            return {}

    #objectId: what is it about (an agent? an object of the world?)
    #objectType: 0 = agent. 1 = object. Added to avoid problems with repeated Ids
    #description: description of the observation in NL
    #importance: memory objects that the agent believes to be important. In generative agents, the authors ask the LLM to generate this score. 1 (purely mundane) to 10 (extremely important)
    #current_game_hour: used to control recency. Use the following format: "2026-05-15 14:13:09"
    #reflection: is it a reflection? Default = False
    #pointers: If it is a reflection, needs to point to the memory objects relevant for this reflection. Default = empty list
    def insertMemoryStream(self, objectId, objectType, description, importance, current_game_hour, reflection = False, pointers = []):
        filename = self.memoryDir+str(self.agentId)+".json"
        
        # 1. Load the existing memory file to check for duplicates
        savedMemory = self.load_from_json(filename)
        # Flag to track if we found and updated a duplicate description
        found_duplicate = False
        str_obj_id = str(objectId) #to compare

        # 2. If the objectId exists, look through its history
        if str_obj_id in savedMemory and isinstance(savedMemory[str_obj_id], list):
            for memory_entry in savedMemory[str_obj_id]:
                # Compare descriptions (lowercased/stripped to avoid spacing/casing mismatches)
                if memory_entry["description"].strip().lower() == description.strip().lower():
                    # Duplicate found! Just update the recent timestamp
                    memory_entry["recent_timestamp"] = current_game_hour
                    found_duplicate = True
                    #print(f"Duplicate found for Object {objectId}. Updated recent_timestamp.")
                    break # Exit loop early

        # 3. If it's a duplicate, save the modified database directly
        if found_duplicate:
            # We call the raw disk writer since we manually updated the dictionary structure
            try:
                with open(filename, 'w', encoding='utf-8') as f:
                    json.dump(savedMemory, f, ensure_ascii=False, indent=4)
                print(f"Memory updated successfully in {filename}")
            except Exception as e:
                print(f"An error occurred while updating memory: {e}")
        else:
            # Generate the embedding vector
            vector = self.generate_embedding(description)
        
            # json
            newMemoryStream = {
                "id": self.nextId,
                "type": objectType,
                "description": description,
                "importance": importance,
                "embedding": vector,
                "creation_timestamp": current_game_hour,
                "recent_timestamp": current_game_hour,
                "reflection": reflection,
                "pointers": pointers
            }

            #since we used nextId, update it
            self.update_next_id()

            #save
            self.save_to_json(str(objectId), newMemoryStream, filename)

    def generate_embedding(self, text):
        """Converts text description into a list of floats."""
        embedding = self.model.encode(text)
        return embedding.tolist()  # Convert numpy array to list for JSON compatibility

    def calculate_cosine_similarity(self, vec_a, vec_b):
        """
        Calculates the cosine similarity between two vectors using NumPy.
        """
        # Ensure they are numpy arrays
        a = np.array(vec_a)
        b = np.array(vec_b)
        
        norm_a = np.linalg.norm(a)
        norm_b = np.linalg.norm(b)
        
        if norm_a > 0 and norm_b > 0:
            return np.dot(a, b) / (norm_a * norm_b)
        return 0.0

    def calculate_recency_score(self, last_retrieved_str):
        """
        Calculates score based on time elapsed since the timestamp string.
        """
        # 1. Convert the string back into a datetime object
        last_time = datetime.strptime(last_retrieved_str, "%Y-%m-%d %H:%M:%S")
    
        # 2. Calculate the difference in hours
        now = datetime.now()
        duration = now - last_time
        # Convert total seconds passed into hours (float)
        hours_passed = duration.total_seconds() / 3600
    
        # 3. Apply the decay formula: 0.995 ^ hours
        return pow(self.decay_factor, hours_passed)

    #In our context, we focus on three main components that, together, produce effective results. 
    #Recency (recently accessed). exponential decay function over the number of sandbox game hours since the memory was last retrieved
    #Importance: memory objects that the agent believes to be important. 0 to 1, LLM generated.
    #Relevance: assigns a higher score to memory objects that are related to the current situation. embedding vector, LLM generated
    def retrieveMemoryStream(self, query, filename, top_k = 3):
        #loads memory first
        savedMemory = self.load_from_json(filename)
        if not savedMemory:
            return []

        
        #importance is already inside the memory, so no need to calculate
        #relevance
        scored_memories = self.calculateRelevance(savedMemory, query)

        #recency
        recency_memories = []
        for memo in scored_memories:
            rec = self.calculate_recency_score(memo["recent_timestamp"])
            memo["recency"] = round(float(rec), 4)
            recency_memories.append(memo)

        #calculate the final score (recency + importance + relevance)
        final_memories = []
        for memo in recency_memories:
            fs = memo["recency"] + memo["importance"] + memo["relevance"]
            memo["fs"] = fs
            final_memories.append(memo)

        # Sort by score descending
        final_memories.sort(key=lambda x: x["fs"], reverse=True)
                
        # Return the top K results formatted
        return [
            {
                "description": m['description'],
                "finalScore": m["fs"],
                "objectId": m['objectId'],
                "type": m['type']
            }
            for m in final_memories[:top_k]
        ]

    #Relevance part
    def calculateRelevance(self, entries, query):
        # Flatten all observations into a single list for comparison
        all_entries = []
        for obj_id, entries in entries.items():
            for entry in entries:
                entry['objectId'] = obj_id
                all_entries.append(entry)

        # Encode query
        query_vec = self.model.encode(query)

        # Calculate scores using the separated method
        scored_memories = []
        for entry in all_entries:
            score = self.calculate_cosine_similarity(query_vec, entry['embedding'])
            #remove the embedding, not needed here anymore (makes it easier to debug)
            del entry["embedding"]
            entry["relevance"] = round(float(score), 4)
            #scored_memories.append((round(float(score), 4), entry))
            scored_memories.append(entry)

        return scored_memories

#testing bed
if __name__ == '__main__':
    newMemory = MemoryModule(1)

    # Get current time
    now = datetime.now()

    # Format it as YYYY-MM-DD HH:MM:SS
    formatted_timestamp = now.strftime("%Y-%m-%d %H:%M:%S")

    newMemory.insertMemoryStream(2, 0, "I met Paul today", 0.8, formatted_timestamp)
    newMemory.insertMemoryStream(10, 1, "The stove is burning", 1, formatted_timestamp)
    newMemory.insertMemoryStream(1, 0, "Maybe i need to meet more people", 0.5, formatted_timestamp, True, [1])

    scores = newMemory.retrieveMemoryStream("I have a stove", newMemory.memoryDir+str(newMemory.agentId)+".json")

    print(scores)