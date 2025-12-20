from .server import app

import uvicorn

def main():
    uvicorn.run(app,port=8080,host="localhost")

main()