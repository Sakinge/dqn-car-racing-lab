import gymnasium as gym
import gymnasium.wrappers as gym_wrap
import torch
import DQN_model as DQN


env = gym.make("CarRacing-v2", continuous=False, render_mode="human")


env = DQN.SkipFrame(env, skip=4)
env = gym_wrap.GrayScaleObservation(env)
env = gym_wrap.ResizeObservation(env, shape=84)
env = gym_wrap.FrameStack(env, num_stack=4)

state, _ = env.reset()

action_n = env.action_space.n


driver = DQN.Agent(
    state.shape,
    action_n,
    load_state='eval',   
    load_model='DQN_200000.pt'
)

while True:
    action = driver.take_action(state)  # epsilon=0 here (pure model inference)
    state, reward, terminated, truncated, _ = env.step(action)

    if terminated or truncated:
        state, _ = env.reset()