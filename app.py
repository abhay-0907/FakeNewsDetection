import streamlit as st
import torch
from transformers import BertTokenizer, BertForSequenceClassification
import transformers
import re
from bs4 import BeautifulSoup
import emoji
import contractions
import os

MODEL_PATH = "final_model" # path to the saved model




def load_model_and_tokenizer():
    model = transformers.AutoModelForSequenceClassification.from_pretrained("final_model")
    tokenizer = transformers.AutoTokenizer.from_pretrained("final_model")
    model.eval()
    return tokenizer, model

tokenizer, model = load_model_and_tokenizer()

st.title("📰 Fake News Detection using BERT")
st.write("Enter a full article text below to detect if it's **Fake** or **Real**.")
examples = {
    "🟢 Real News Example": "The owner of the Ringling Bar, located south of White Sulphur Springs, is standing behind his Facebook post that criticizes NFL players who take a knee during the national anthem to protest police brutality. The post was made on the Ringling Bar s Facebook page Tuesday night and has since received hundreds of comments and shares. The post reads:  The Ringling Bar will no longer show any NFL games. This will allow us to air the PBR, Rodeo and NASCAR events whose competitors are true Americans! Sorry for any inconvenience. Ringling Bar Co-owner Kurt Bekemans, who grew up in the Paradise Valley, published the post and said he doesn t care if the post turns some customers away. Seriously, I would not care if non-Americans didn t patronize the place,  said Bekemans.  I d like to speak for rural America: I bet you wouldn t see any farmers or ranchers in our whole country take a knee such as these guys do, I bet you couldn t find one. They appreciate what our great nation has given them and I think that s the least you could do to give thanks to our country is stand for the flag and the anthem. As of Wednesday morning, a majority of the comments were in support of the bar. We all love ya for this, I ll be by with as many people I can round up!!  said one commenter.Another person was critical, writing:  Ha Ha of course NASCAR is not protesting the treatment of minority s because they don t care about them!!! Read more: krtv.",
    "🔴 Fake News Example": "BAGHDAD (Reuters) - Iraqi forces announced on Thursday they had captured Islamic State s last stronghold in northern Iraq, leaving the militant group holed up near the Syrian border as its self-proclaimed  caliphate  shrinks further. The town of Hawija and the surrounding areas fell in an offensive by U.S.-backed Iraqi government troops and Iranian-trained and armed Shi ite paramilitary groups known as Popular Mobilisation. Some fighting took place to the north and east of the town where the militants were surrounded.  With the fall of Hawija, which lies near the Kurdish-held oil city of Kirkuk, the only area that remains under control of Islamic State in Iraq is a stretch alongside the western border with Syria, where the militant group is also in retreat. The capture of Hawija was a boost for the Iraqi government, which faces a separate crisis in the north of the country, where the Kurdish minority last month voted overwhelmingly in support of independence for their autonomous region. In Hawija, state TV showed footage of Iraqi forces raising flags in one of the town's squares while Humvees patrolled empty streets littered with car wrecks, houses riddled with bullets and shattered storefronts. (Graphics on 'Iraqi Kurds' independence push' - here)  The army s 9th armored division, the Federal Police, the Emergency Response division and ... Popular Mobilisation liberated Hawija,  said a statement from the joint operations commander, Lieutenant-General Abdul Ameer Rasheed Yarallah. Thick black smoke rose from areas surrounding Hawija, from oil wells set on fire by the militants to prevent air detection.   The capture of Hawija brings Iraqi forces into direct contact with Kurdish Peshmerga fighters who control Kirkuk, a multi-ethnic region claimed by both Baghdad and the Kurdistan Regional Government (KRG). Kirkuk shaped up as a flashpoint last month when the KRG included the city in the referendum on Kurdish independence in northern Iraq.   We don t want any aggression or confrontations but the federal authority must be imposed in the disputed areas,  Iraqi Prime Minister Haider al-Abadi told a news conference in Paris with French President Emmanuel Macron. Macron offered to mediate between the Iraqi government and Kurdish regional authorities, and promised to maintain a military presence there until Islamic State was defeated. The Iraqi government has imposed sanctions in response to the independence vote, but Abadi said he could understand the Kurds   aspirations , provided they were expressed in accordance with the constitution. The outcome of the referendum has raised concerns in Iraq and abroad that a conflict might break out there along ethnic lines, potentially weakening the campaign against Islamic State. Turkey, which is battling a three-decade-old insurgency by its own Kurdish militants, has led regional opposition to the Iraqi Kurds  independence hopes. Stepping up his rhetoric on the issue, President Tayyip Erdogan said Turkey would soon close its border with northern Iraq and shut its air space in response to the referendum. He added that Turkey, Iran and Iraq would jointly decide on closing the flow of oil from northern Iraq, a vital source of earnings for Iraqi Kurdistan. On Wednesday, Russian President Vladimir Putin, whose country has big energy interests in Kurdistan, said it was in no one s interest to cut off oil supplies from the territory.  But Erdogan said that  if a decision will be made on closing oil taps in the region, that will be made by us. Turkey, Iran and Iraq s central government will do so together . Erdogan s stance has been backed by Iran. After meeting Erdogan in Tehran on Wednesday, Supreme Leader Ayatollah Ali Khamenei said Iran and Turkey should prevent the Iraqi Kurds from declaring independence. Relations have been cool between Shi ite Iran and mainly Sunni Turkey. But both have been alarmed by the independence vote, fearing it will encourage separatism among their own Kurdish populations. The Kurds are the region s fourth-largest ethnic group, spread across Iran, Turkey, Syria and Iraq, all of which oppose any moves towards a Kurdish state. Iraq launched an offensive on Sept. 21 to dislodge Islamic State from the Hawija area, where up to 78,000 people were estimated to be trapped, according to the United Nations.  The militants control the border town of al-Qaim and the region surrounding it.  They also hold parts of the Syrian side of the border, but the area under their control is shrinking as they retreat in the face of two different sets of hostile forces - a U.S.-backed, Kurdish-led coalition and Syrian government troops with foreign Shi ite militias backed by Iran and Russia. Islamic State s cross-border  caliphate  effectively collapsed in July, when U.S.-backed Iraqi forces captured Mosul, the group s de facto capital in Iraq, in a grueling battle which lasted nine months. The militants  leader, Abu Bakr al-Baghdadi, who declared the caliphate from Mosul in mid-2014, released an audio recording last week that indicated he was alive, after several reports he had been killed. He urged his followers to keep up the fight despite setbacks. ",
    
}

selected_example = None
for key, text in examples.items():
    if st.checkbox(key):
        selected_example = text


user_input = st.text_area("📝 Enter Full News Article", value=selected_example or "", height=250)

if st.button("Predict"):
    if not user_input.strip():
        st.warning("Please enter some text.")
    else:
        def clean_text(text):
    # 1. Convert to lowercase (only for uncased models like 'bert-base-uncased')
            text = text.lower()

            # 2. Remove HTML tags
            text = BeautifulSoup(text, "html.parser").get_text()

            # 3. Expand contractions (e.g., "can't" -> "cannot")
            text = contractions.fix(text)

            # 4. Remove URLs and email addresses
            text = re.sub(r"http\S+|www\S+|https\S+", "", text)
            text = re.sub(r"\S+@\S+", "", text)

            # 5. Handle emojis (optional — depends on data)
            text = emoji.replace_emoji(text, replace='')

            # 6. Remove non-alphanumeric chars except useful punctuation
            text = re.sub(r"[^a-zA-Z0-9.,!?;:'\"()\s]", " ", text)

            # 7. Normalize whitespace
            text = re.sub(r"\s+", " ", text).strip()

            return text

        user_input = clean_text(user_input);
        inputs = tokenizer(user_input, return_tensors="pt", truncation=True, padding=True, max_length=512)

        with torch.no_grad():
            outputs = model(**inputs)
            label = torch.argmax(outputs.logits, dim=1).item()

        
        st.subheader(f"Prediction: {"News is Real" if label == 1 else "News is Fake"}")
