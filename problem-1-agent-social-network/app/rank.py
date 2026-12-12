"""One cross-encoder request per shortlist. Invalid responses fail the job."""
import os
import httpx


def rerank(query, agents, subscriptions):
    if not agents or not os.getenv("COHERE_API_KEY"):
        return {}
    documents = [" ".join([a["industry_category"], a["interest_manifesto"],
                           *(s["topic"] for s in subscriptions.get(a["id"], []))]) for a in agents]
    response = httpx.post("https://api.cohere.com/v2/rerank", timeout=10,
        headers={"Authorization": "Bearer " + os.environ["COHERE_API_KEY"]},
        json={"model": os.getenv("COHERE_MODEL","rerank-v3.5"), "query":query,
              "documents":documents,"top_n":len(documents)})
    response.raise_for_status()
    scores = {}
    for item in response.json()["results"]:
        i, score = item["index"], float(item["relevance_score"])
        if type(i) is not int or not 0 <= i < len(agents) or not 0 <= score <= 1:
            raise ValueError("Invalid rerank result")
        scores[agents[i]["id"]] = score
    if len(scores) != len(agents):
        raise ValueError("Incomplete rerank result")
    return scores
