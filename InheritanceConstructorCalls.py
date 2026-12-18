"""
Python never calls the base class's __init__ by itself. That's the key difference from languages like C++, Java or C#. 
Creating an object runs two steps:

1. __new__ allocates the object.
2. Python looks up one __init__ along the class's method resolution order and runs it. That's the first __init__ it finds, starting from the subclass.

If the subclass defines __init__, that's the only one Python runs. The base class's constructor runs only if the subclass calls it, with super().__init__() or Base.__init__(self). 
The only "automatic" case is when the subclass defines no __init__ at all: then the lookup finds the base's and runs that instead.
"""
class Base:
    def __init__(self):
        print("Base.__init__")
        self.ready = True

class NoCall(Base):
    def __init__(self):
        print("NoCall.__init__")

class Calls(Base):
    def __init__(self):
        print("Calls.__init__ before")
        super().__init__()
        print("Calls.__init__ after")

if __name__ == "__main__":
    nocall:NoCall = NoCall()        # prints only "NoCall.__init__". Base.__init__ never runs, so the object has no .ready
    # Assert attribute IS absent
    assert not hasattr(nocall, "ready"), f"Unexpected 'ready' attribute!"
    print()
    call: Calls = Calls()         # "Calls.__init__ before", "Base.__init__", "Calls.__init__ after"
    # Assert attribute IS present
    assert hasattr(call, "ready"), f"Attribute is missing"