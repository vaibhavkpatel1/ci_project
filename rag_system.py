# The system under test: corpus, chunking, BM25, grounded prompt and the Ollama call.
import json
import math
import os
import re
from collections import Counter

import httpx
import numpy as np

OLLAMA_URL = os.environ.get("OLLAMA_URL", "http://localhost:11434")
OLLAMA_API_KEY = os.environ.get("OLLAMA_API_KEY")
MODEL = os.environ.get("RAG_MODEL", "qwen2.5:1.5b")
NOT_FOUND = 'Not in the documents.'
CIRCULARS = json.loads('[{"doc_id": "RBI/2025-26/45", "date": "2025-06-12", "department": "Department of Payment and Settlement Systems", "topic": "Payments", "subject": "Unified Payments Interface (UPI) - Transaction limits for specified categories", "supersedes": [], "amends": [], "paragraphs": ["1. UPI has become the most widely used retail payment system in the country. To support its use for larger payments, the per-transaction and daily limits in UPI for specified categories are fixed as given in the table below.", "Category: Person-to-person transfers; Per-transaction limit: Rs. 1,00,000; Daily limit: Rs. 1,00,000", "Category: Tax payments; Per-transaction limit: Rs. 1,00,000; Daily limit: Rs. 2,00,000", "Category: Hospitals and educational institutions; Per-transaction limit: Rs. 5,00,000; Daily limit: Rs. 5,00,000", "Category: Capital markets and insurance; Per-transaction limit: Rs. 2,00,000; Daily limit: Rs. 2,00,000", "2. Banks and UPI applications may fix lower limits based on their own risk assessment.", "3. These limits shall come into force from July 1, 2025."]}, {"doc_id": "RBI/2026-27/58", "date": "2026-09-03", "department": "Department of Regulation", "topic": "KYC", "subject": "Know Your Customer (KYC) - Periodic updation of customer records", "supersedes": [], "amends": [], "paragraphs": ["1. Please refer to the Master Direction - Know Your Customer (KYC) Direction, 2016, which requires regulated entities to keep the identification records of their customers current and accurate throughout the business relationship.", "2. On a review, it has been decided that regulated entities shall carry out periodic updation of KYC at the intervals given in the table below. The interval depends on the risk category that the regulated entity has assigned to the customer under its customer acceptance policy.", "Risk category: High; Updation interval: At least once every 2 years; Modes allowed: Branch visit or V-CIP", "Risk category: Medium; Updation interval: At least once every 8 years; Modes allowed: Self-declaration or V-CIP", "Risk category: Low; Updation interval: At least once every 10 years; Modes allowed: Self-declaration through any registered channel", "3. Where there is no change in the KYC information of a customer, a self-declaration to that effect shall be sufficient to complete the periodic updation. The self-declaration may be obtained through the registered email address, the registered mobile number, internet banking, ATMs, or a signed letter. Regulated entities shall not insist on a fresh set of documents in such cases.", "4. Where only the address of the customer has changed, the customer may furnish a self-declaration of the new address through any of the channels mentioned above. The regulated entity shall verify the declared address, through positive confirmation, within two months of receiving it.", "5. Before restricting any operations in an account, regulated entities shall send the customer at least three advance intimations, including at least one by letter, about the pending updation. An account shall not be frozen solely because the periodic updation of KYC is pending.", "6. These instructions shall come into force with immediate effect."]}, {"doc_id": "RBI/2026-27/61", "date": "2026-09-18", "department": "Department of Payment and Settlement Systems", "topic": "Payments", "subject": "Unified Payments Interface (UPI) - Revision of transaction limits for specified categories", "supersedes": ["RBI/2025-26/45"], "amends": [], "paragraphs": ["1. This circular supersedes circular RBI/2025-26/45 dated June 12, 2025 on transaction limits in UPI for specified categories.", "2. With a view to supporting high-value digital payments in specified categories, it has been decided to revise the per-transaction and daily limits in UPI as given in the table below. The limits apply to every payer, irrespective of the bank or the UPI application used.", "Category: Person-to-person transfers; Per-transaction limit: Rs. 1,00,000; Daily limit: Rs. 1,00,000", "Category: Tax payments; Per-transaction limit: Rs. 5,00,000; Daily limit: Rs. 5,00,000", "Category: Hospitals and educational institutions; Per-transaction limit: Rs. 5,00,000; Daily limit: Rs. 10,00,000", "Category: Capital markets and insurance; Per-transaction limit: Rs. 2,00,000; Daily limit: Rs. 10,00,000", "3. Banks and UPI applications may fix lower limits based on their own risk assessment, but shall not exceed the limits above. Customers shall be informed of any lower limit through the application before it takes effect.", "4. The National Payments Corporation of India (NPCI) shall issue the necessary operational instructions to all participants within 30 days of the date of this circular.", "5. This directive is issued under Section 10(2) read with Section 18 of the Payment and Settlement Systems Act, 2007 (Act 51 of 2007)."]}, {"doc_id": "RBI/2026-27/64", "date": "2026-10-01", "department": "Department of Regulation", "topic": "KYC", "subject": "Video-based Customer Identification Process (V-CIP) - Revised instructions", "supersedes": [], "amends": [], "paragraphs": ["1. Please refer to Section 18 of the Master Direction - Know Your Customer (KYC) Direction, 2016 on the Video-based Customer Identification Process (V-CIP).", "2. V-CIP is a consent-based method of customer identification in which an official of the regulated entity holds a live, face-to-face video interaction with the customer to obtain identification information, verify documents, and capture a live photograph of the customer.", "3. Regulated entities shall ensure that: (a) the video call originates from within India, which shall be confirmed through geo-tagging of the customer\'s location; (b) a liveness check is carried out to guard against spoofing, such as pre-recorded videos or masks; (c) the interaction is conducted by a trained official and not by an automated system; and (d) the sequence and type of questions are varied, to establish that the interaction is happening in real time.", "4. The complete video recording, along with the date and time stamp, shall be stored in a safe and secure manner and retained for at least five years after the business relationship with the customer ends.", "5. Customers whose accounts were opened through V-CIP may also complete their periodic updation of KYC through the same process.", "6. These instructions shall come into force from November 1, 2026."]}, {"doc_id": "RBI/2026-27/66", "date": "2026-10-06", "department": "Foreign Exchange Department", "topic": "Foreign exchange", "subject": "Liberalised Remittance Scheme (LRS) - Limits and documentation", "supersedes": [], "amends": [], "paragraphs": ["1. Under the Liberalised Remittance Scheme (LRS), resident individuals may remit up to USD 250,000 per financial year (April to March) for permitted current or capital account transactions.", "2. Every remittance under the LRS shall be made through an Authorised Dealer bank, which shall obtain Form A2 from the remitter along with the remitter\'s Permanent Account Number (PAN).", "3. Authorised Dealer banks shall collect Tax Collected at Source (TCS) where applicable, and shall report each remittance in the daily return on LRS transactions.", "4. Remittances for buying lottery tickets, or for margin trading on overseas exchanges, are not permitted under the Scheme."]}, {"doc_id": "RBI/2026-27/68", "date": "2026-10-07", "department": "Department of Payment and Settlement Systems", "topic": "Payments", "subject": "RTGS and NEFT - Availability, minimum amount and charges", "supersedes": [], "amends": [], "paragraphs": ["1. The Real Time Gross Settlement (RTGS) system and the National Electronic Funds Transfer (NEFT) system shall be available to customers on all days of the year, round the clock.", "2. The minimum amount for an RTGS transaction is Rs. 2,00,000. There is no minimum or maximum amount for NEFT transactions.", "3. Banks shall not levy any charge on savings account customers for online NEFT and RTGS transactions.", "4. Member banks shall credit the beneficiary\'s account within 30 minutes of the settlement of each RTGS transaction or NEFT batch."]}, {"doc_id": "RBI/2026-27/70", "date": "2026-10-09", "department": "Department of Regulation", "topic": "Grievance redressal", "subject": "Internal Ombudsman in banks - Strengthening of grievance redressal", "supersedes": [], "amends": [], "paragraphs": ["1. Banks are required to have an Internal Ombudsman (IO), who reviews every complaint that the bank proposes to reject, fully or partly, before the final decision is communicated to the customer.", "2. To strengthen this arrangement, it has been decided that: (a) every complaint that is partly or wholly rejected by the bank shall be escalated to the IO automatically, without the customer having to ask for it; (b) the IO shall examine the complaint and convey a decision within 20 days of receiving it; and (c) the IO shall have access to all the records and staff needed to examine the complaint.", "3. The IO shall be appointed for a fixed term of three to five years and shall not have worked with the bank or any of its group entities during the preceding three years.", "4. Banks shall disclose on their websites, every year, the number of complaints reviewed by the IO, the number in which the IO overturned the bank\'s decision, and the average time taken for the review.", "5. When the final reply of the bank rejects a complaint, the bank shall inform the customer that they may approach the RBI Ombudsman under the Reserve Bank - Integrated Ombudsman Scheme, 2021."]}, {"doc_id": "RBI/2026-27/73", "date": "2026-10-22", "department": "Consumer Education and Protection Department", "topic": "Grievance redressal", "subject": "Escalation of unresolved complaints to the RBI Ombudsman", "supersedes": [], "amends": [], "paragraphs": ["1. Under the Reserve Bank - Integrated Ombudsman Scheme, 2021 (the Scheme), a customer may file a complaint with the RBI Ombudsman if the regulated entity has rejected the complaint, has not replied within 30 days, or the customer is not satisfied with the reply.", "2. A complaint may be filed online through the Complaint Management System portal, by email, or by post to the Centralised Receipt and Processing Centre. It shall be filed within one year of receiving the reply of the regulated entity or, where no reply was received, within one year and 30 days of the date of the original complaint.", "3. The Ombudsman may award compensation of up to Rs. 20 lakh for the consequential loss suffered by the complainant and, in addition, up to Rs. 1 lakh for the loss of time, the expenses incurred, and the harassment or mental anguish suffered by the complainant.", "4. Regulated entities shall prominently display the main features of the Scheme, along with the name and contact details of their Principal Nodal Officer, at all branches and on their websites and mobile applications.", "5. A complaint shall not lie with the Ombudsman if the same matter is already pending before a court, tribunal or another forum, or if the complaint was not first made to the regulated entity concerned."]}, {"doc_id": "RBI/2026-27/77", "date": "2026-11-04", "department": "Department of Payment and Settlement Systems", "topic": "Fraud", "subject": "Reporting of frauds by payment system operators - Timelines", "supersedes": [], "amends": [], "paragraphs": ["1. Authorised payment system operators shall report every fraud in their payment systems to the Reserve Bank through the fraud reporting module of the supervisory portal, irrespective of the amount involved.", "2. The time allowed for reporting a fraud depends on the amount involved, as given in the table below. The time is counted from the detection of the fraud, and not from the date on which it took place.", "Amount involved: Below Rs. 1 lakh; Report within: 7 days of detection; Also inform: Board, through a monthly summary", "Amount involved: Rs. 1 lakh to below Rs. 1 crore; Report within: 3 days of detection; Also inform: Head of fraud risk management", "Amount involved: Rs. 1 crore and above; Report within: 24 hours of detection; Also inform: Chief Executive Officer", "3. Operators shall also report suspected cases of account takeover, SIM swap or phishing in which customer credentials were compromised, even where no money was lost.", "4. A quarterly review of frauds, covering the root causes and the steps taken to prevent repeat cases, shall be placed before the Board of the operator.", "5. These instructions shall come into force from January 1, 2027."]}, {"doc_id": "RBI/2026-27/81", "date": "2026-11-20", "department": "Department of Regulation", "topic": "Grievance redressal", "subject": "Internal Ombudsman in banks - Revised timeline for decisions", "supersedes": [], "amends": ["RBI/2026-27/70"], "paragraphs": ["1. Please refer to paragraph 2(b) of circular RBI/2026-27/70 dated October 9, 2026, under which the Internal Ombudsman (IO) shall convey a decision within 20 days of receiving a complaint.", "2. On a review of the time taken by banks, it has been decided that the IO shall convey a decision within 15 days of receiving the complaint.", "3. All other instructions in circular RBI/2026-27/70 remain unchanged. These instructions shall come into force with immediate effect."]}]')
STOPWORDS = set(['a', 'an', 'and', 'any', 'are', 'as', 'at', 'be', 'been', 'by', 'can', 'do', 'does', 'for', 'from', 'has', 'have', 'how', 'i', 'if', 'in', 'into', 'is', 'it', 'its', 'may', 'me', 'my', 'of', 'on', 'or', 'our', 'shall', 'should', 'so', 'that', 'the', 'their', 'them', 'there', 'these', 'this', 'to', 'was', 'we', 'what', 'when', 'where', 'which', 'who', 'will', 'with', 'within', 'would', 'you', 'your'])
TOKEN_RE = re.compile('rbi/\\d{4}-\\d{2}/\\d+|\\d{1,3}(?:,\\d{2,3})+|[a-z0-9]+(?:-[a-z0-9]+)*')

def recursive_chunks(text, max_chars=500, separators=("\n\n", "\n", ". ", " ")):
    """Last week's Exercise 3B: split at the biggest natural boundary that fits."""
    text = text.strip()
    if len(text) <= max_chars:
        return [text] if text else []
    if not separators:
        return [text[i:i + max_chars].strip() for i in range(0, len(text), max_chars)]
    sep, finer = separators[0], separators[1:]
    chunks, current = [], ""
    for piece in re.split(f"(?<={re.escape(sep)})", text):
        if len(current) + len(piece) <= max_chars:
            current += piece
            continue
        if current.strip():
            chunks.append(current.strip())
        current = ""
        if len(piece) <= max_chars:
            current = piece
        else:
            chunks.extend(recursive_chunks(piece, max_chars, finer))
    if current.strip():
        chunks.append(current.strip())
    return chunks


def structure_chunks(doc, max_chars=500):
    """Last week's Exercise 3C: one section per numbered paragraph, with a header line on every chunk."""
    header = f"[{doc['doc_id']}] {doc['subject']}\n"
    return [header + piece
            for section in re.split(r"\n\n(?=\d+\. )", doc["text"])
            for piece in recursive_chunks(section, max_chars)]


def tokenize(text):
    tokens = []

    for t in TOKEN_RE.findall(text.lower()):
        if t[0].isdigit():
            t = t.replace(",", "")
        if t not in STOPWORDS:
            tokens.append(t)
    return tokens


def bm25_term(tf, df, n_docs, doc_len, avg_len, k1=1.2, b=0.75):
    if tf == 0:
        return 0.0
    idf = math.log(1 + (n_docs - df + 0.5) / (df + 0.5))
    tf_part = tf * (k1 + 1) / (tf + k1 * (1 - b + b * doc_len / avg_len))
    return idf * tf_part


class BM25:
    def __init__(self, k1=1.2, b=0.75):
        self.k1, self.b = k1, b

    def fit(self, texts):
        self.tfs = [Counter(tokenize(t)) for t in texts]          # token counts, one Counter per text
        self.n = len(self.tfs)
        self.lengths = [sum(tf.values()) for tf in self.tfs]
        self.avg_len = sum(self.lengths) / self.n if self.n else 0.0
        self.df = Counter(token for tf in self.tfs for token in tf)  # each Counter's keys are distinct
        return self

    def scores(self, query):
        out = np.zeros(self.n)
        for token in set(tokenize(query)):
            if token not in self.df:
                continue
            for i, tf in enumerate(self.tfs):
                if token in tf:
                    out[i] += bm25_term(tf[token], self.df[token], self.n, self.lengths[i], self.avg_len,
                                        self.k1, self.b)
        return out

    def search(self, query, k=5):
        s = self.scores(query)
        order = [i for i in np.argsort(-s, kind="stable") if s[i] > 0][:k]
        return [(int(i), float(s[i])) for i in order]


def build_grounded_prompt(question, chunks):
    sources = "\n\n".join(f"[{i}] {c['doc_id']} ({c['date']})\n{c['text']}" for i, c in enumerate(chunks, start=1))
    rules = ("Answer the question using only the numbered sources below.\n"
             "After each sentence, cite the sources it uses in square brackets, like [1] or [2][3].\n"
             f"If the sources do not contain the answer, reply exactly: {NOT_FOUND}\n"
             "If two sources disagree, follow the most recent one and say that the rule changed.\n"
             "Keep the answer short.")
    return f"{rules}\n\nSources:\n{sources}\n\nQuestion: {question}\nAnswer:"


DOCS = [{**c, "text": "\n\n".join(c["paragraphs"])} for c in CIRCULARS]
CHUNKS = [{"chunk_id": f"{d['doc_id']}#{i}", "doc_id": d["doc_id"], "date": d["date"], "text": t}
          for d in DOCS for i, t in enumerate(structure_chunks(d))]
BM25_INDEX = BM25().fit([c["text"] for c in CHUNKS])


def rag_answer(question, k=3):
    chunks = [CHUNKS[i] for i, _ in BM25_INDEX.search(question, k)]
    headers = {"Authorization": f"Bearer {OLLAMA_API_KEY}"} if OLLAMA_API_KEY else {}
    r = httpx.post(f"{OLLAMA_URL}/api/chat", headers=headers, timeout=600, json={
        "model": MODEL, "stream": False, "options": {"temperature": 0, "num_ctx": 4096},
        "messages": [{"role": "user", "content": build_grounded_prompt(question, chunks)}]})
    r.raise_for_status()
    return {"answer": r.json()["message"]["content"].strip(), "contexts": [c["text"] for c in chunks]}
