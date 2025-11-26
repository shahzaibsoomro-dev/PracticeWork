#### ASYNC PROGRAMMING

## asyncio for managing many tasks indepently
## threads with parallel tasks that share data with minimal usage  - shares same data
## processes operates indepently - use it for cpu intensive tasks

# Event loop
- Core that manages and distributes tasks
- asyncio.run() starts event loop, it gets coroutine object as input and coroutine function retuns that coroutine object. So it's like we call coroutine function to get coroutine object and then pass that object to asyncio.run()

# coroutine
-  

# task
- task is a way to schedule coroutine as soon as possbile(concurrently)
- We create task using asyncio.create_task 

# Gather
- It can automatically create tasks and executes and gathers the results in list
- Not good at error handling

# TaskGroup
- asyncio.TaskGroup() we need to use it with context manager

# sleep


# lock
- asyncio.lock, when we want only one coroutine to aquire resource

# Semaphore
- it is similar to lock, but i allows multiple coroutines to access resources

# Event
- it's flag, which blocks areas of the code to execute