
# **GridWorld Reinforcement Learning Agent**

This project implements a **Q-Learning agent** that navigates a 40×40 GridWorld environment provided through the **NotExponential RL API**.
The agent interacts with the world using the official API, learns from rewards, avoids traps, and progressively reduces exploration using per-state epsilon decay.

---

##  **Features**

###  **Q-Learning Agent**

* Tabular Q-Learning (Q[s, a])
* Discount factor, learning rate, and customizable parameters
* Per-state epsilon decay for adaptive exploration
* Trap-aware decision making
* Goal-directed action bias (moves toward discovered goal)
* Safe-move exploration strategy
* Save/Load functionality for persistent learning

###  **API Client**

Handles communication with the GridWorld RL server:

* Enter a world
* Get current location
* Make moves (N, E, S, W)
* Receive rewards
* Retrieve score
* Automatic retry on failed network operations

---

##  **Project Structure**

```
.
├── agent.py          # Q-Learning agent implementation
├── api_client.py     # API client for GridWorld interaction
├── train.py          # Training loop for interacting with the GridWorld
└── README.md
```

---

#  **How the Agent Works**

## **1. State Representation**

Each position `(x, y)` is mapped to a single integer index:

```
state_idx = y * grid_size + x
```

## **2. Action Selection**

The agent chooses actions using a blended strategy:

### **Exploration**

Random safe moves that avoid known traps.

### **Exploitation**

* Prefer moves that reduce Manhattan distance to the known goal
* Otherwise pick the greedy action with the highest Q-value

## **3. Learning (Update Rule)**

The standard Q-Learning update:

```
Q[s, a] = Q[s, a] + α * (reward + γ * max(Q[s']) − Q[s, a])
```

## **4. Epsilon Decay (Per State)**

Each state has its own epsilon:

```
eps = max(eps_min, eps * eps_decay)
```

This ensures frequently visited states become more exploitative.

---

# **API Usage Flow**

Typical loop:

```python
world_id = api.enter_world(123)
world, state = api.get_location()

while True:
    s_idx = agent.state_to_idx(state)
    action_idx = agent.choose_action(s_idx)
    action = agent.ACTIONS[action_idx]

    reward, new_state = api.make_move(world_id, action)
    s2_idx = agent.state_to_idx(new_state)

    agent.update(s_idx, action_idx, reward, s2_idx)
    state = new_state
```

---

# **Saving & Loading Agent**

```python
agent.save("models/q_agent.pkl")
agent.load("models/q_agent.pkl")
```

---

#  **Requirements**

* Python 3.10+
* numpy
* requests

Install dependencies:

```
pip install -r requirements.txt
```

---


#  **Training Script (train.py)**

The `train.py` file runs the full training loop that interacts with the GridWorld API and updates the Q-table over multiple episodes.

### Loads Q-table for the selected world

Saved under:

```
q_tables/world_<id>.pkl
```

### Enters the world (with retry handling)

### For each episode:

* Requests a valid starting location
* Runs up to `max_steps`
* Selects an action using the agent
* Makes a move via the API
* Receives reward and new state
* Detects terminal states (goal/trap)
* Updates Q-table using Q-learning
* Saves progress after every episode

###  Trap & Goal Handling

If the episode ends:

* **Reward > 1000** → mark as goal
* **Otherwise** → mark as trap

This allows the agent to gradually map the world safely.

###  Example run command:

```
python train.py
```

---

### (Optional) Code snippet from train.py

```python
api = GridWorldAPI(API_KEY, TEAM_ID, USER_ID)
agent = QLearningAgent()

run_world(world_id=5, api=api, agent=agent, episodes=5)

print("Final scores:", api.get_score())
```
