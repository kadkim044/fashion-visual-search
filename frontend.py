from src.inference import (
    load_resources,
    get_transform,
    get_embedding,
    search_similar
)

from download_artifacts import main as download_artifacts

import streamlit as st
import requests
from PIL import Image
from app.config import IMAGE_DIR

@st.cache_resource
def initialize_resources():
    download_artifacts()
    return load_resources(), get_transform()
(resources, transform) = initialize_resources()
model, device, index, gallery_ids, gallery_categories = resources

st.title("Fashion Visual Search")
st.write("Upload an image of a fashion item to discover visually similar products from our collection, powered by AI.")
uploaded_file=st.file_uploader(label="Image",type=["jpg","jpeg","png"])
if uploaded_file !=None:
    selected_k=st.selectbox("Number of results",options=[5,10,20],index=1)
    outer_cols=st.columns(2)
    img=Image.open(uploaded_file).convert("RGB")
    outer_cols[0].image(img,width="stretch")
    outer_cols[0].caption("Your query image.")
    with outer_cols[1]:
        if st.button("search",width="stretch"):
            files={"file":(uploaded_file.name,uploaded_file.getvalue(),uploaded_file.type)}
            try:
                query_embedding = get_embedding(
                    model, img, transform, device
                )
                D, I, categories = search_similar(
                    index,
                    query_embedding,
                    gallery_ids,
                    gallery_categories,
                    k=selected_k
                )
                ids = I[0]
                categories = categories[0]
                scores = D[0]
                
                
                #response=requests.post("http://127.0.0.1:8000/search",files=files,timeout=60
                #                       ,params={"k":selected_k})
                #response.raise_for_status()
                #data=response.json()
                #ids=data["ids"][0]
                #categories=data["categories"][0]
                #scores = data["scores"]
                st.subheader("Similar products")
                cols=st.columns(5)
                for i,image_id in enumerate(ids):
                    image_path=IMAGE_DIR / f"{image_id}.jpg"
                    product_image = Image.open(image_path).convert("RGB")
                    with cols[i%5]:
                        st.image(product_image, width="stretch")
                        st.caption(
                            f"**{categories[i]}**\n\n"
                            f"Similarity: {scores[i]:.2f}")
            except requests.RequestException as e:
                st.error(f"Search API error: {e}")
            except (KeyError, IndexError, ValueError) as e:
                st.error(f"Unexpected API response: {e}")
            except FileNotFoundError:
                st.error("One of the retrieved product images could not be found.")
            except Exception as e:
                st.error(f"Search failed: {e}")
