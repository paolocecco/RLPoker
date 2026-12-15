class AgentWrapper():
    def __init__(self, fn, name=None):
        self.fn = fn
        self.use_raw = True
        if name:
            self.name = name
        else:
            self.name = getattr(fn, "__name__", type(fn).__name__)
        


    def step(self, state):
        return self.fn(state)

    def eval_step(self, state):
        return (self.fn(state), {})

    def reset(self):
        if hasattr(self.fn,"reset"):
            self.fn.reset()