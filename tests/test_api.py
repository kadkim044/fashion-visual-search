from fastapi.testclient import TestClient
from app.main import app
from pathlib import Path


client=TestClient(app)

def test_health_check():
    response=client.get("/")
    assert response.status_code==200
    assert response.json()=={"status":200}
def test_search_valid_image():
    image_path=Path("data/raw/images/1577.jpg")
    with open(image_path,"rb") as image:
        response=client.post(
            "/search",
            files={"file":("1577.jpg", image, "image/jpg")},
            params={"k":5}
        )
    assert response.status_code==200
    data=response.json()
    assert len(data["ids"][0]) == 5
    assert len(data["categories"][0]) == 5
    assert len(data["scores"]) == 5 
def test_search_invalid_image():
    response = client.post(
        "/search",
        files={
            "file": (
                "fake.jpg",
                b"This is not an image",
                "image/jpeg")}
    )
    assert response.status_code == 400