Project which "tries to" decouple the memory model from the simulation of the Generative Agents project: https://github.com/joonspk-research/generative_agents/tree/main

MemoryModule is the class which deals with memory. It also counts with a __main to test things, but you can instantiate objects anywhere.

There is a folder named "memory", where the memory data stays stored in json format. Filenames are agent's ID (for instance, 1.json).

Summary of methods:
__init__(self, agentId): starts an object for an agent (agentId).

load_id_control(self): loads next memory id. Used for controlling the next id to be used (like an auto increment in DB).

save_id_control(self): loads next memory id. Used for controlling the next id to be used (like an auto increment in DB).

update_next_id(self): updates next memory id (+1). Used for controlling the next id to be used (like an auto increment in DB).

save_to_json(self, key, data, filename): saves a new information (data) about something (key) into the memory (filename).

load_from_json(self, filename): loads the memory from someone.

insertMemoryStream(self, objectId, objectType, description, importance, current_game_hour, reflection = False, pointers = []): tries to insert a new item (objectId, objectType, description, importance) into an agent's memory.
#objectId: what is it about (an agent? an object of the world?)
#objectType: 0 = agent. 1 = object. Added to avoid problems with repeated Ids
#description: description of the observation in NL
#importance: memory objects that the agent believes to be important. In generative agents, the authors ask the LLM to generate this score. 1 (purely mundane) to 10 (extremely important)
#current_game_hour: used to control recency. Use the following format: "2026-05-15 14:13:09".
#reflection: is it a reflection? Default = False
#pointers: If it is a reflection, needs to point to the memory objects relevant for this reflection. Default = empty list
This method calls save_to_json, if a new memory is inserted.

generate_embedding(self, text): generates embedding from a text. Using "all-mpnet-base-v2" model, for 768 size embeddings.

calculate_cosine_similarity(self, vec_a, vec_b): for relevance distance between embeddings.

calculateRelevance(self, entries, query): for relevance score. Calls calculate_cosine_similarity.

calculate_recency_score(self, last_retrieved_str): for recency score, using timestamps.

retrieveMemoryStream(self, query, filename, top_k = 3): checks the memory to find the (top_k) occurrences similar with (query). Uses recency, importance, and relevance.

