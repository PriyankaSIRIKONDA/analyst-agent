# Demo video: 3 minutes

Record the live page at 1280 px wide, browser zoom 125%, notifications off. Ask each question once before
recording, so that the service is warm and you know the answers.

| Time | On screen | Say |
|---|---|---|
| 0:00 | The page, empty | "Small businesses have data and no analyst. This answers questions in plain language, and shows why you can trust the answer." |
| 0:15 | Click "Which 5 products generated the most revenue?" | "It finds the tables, writes the SQL, runs it read-only, and explains the result." |
| 0:35 | Open the SQL, then the data | "Every answer comes with its query and its rows. A number that is not in the data gets a warning." |
| 0:55 | "How many VIP customers do we have?" | "VIP is not a column. The definition is in a company document, and the answer cites it." |
| 1:15 | "Quel est le chiffre d'affaires par année ?" | "It works in French too." |
| 1:30 | Type "Delete all orders from 2023" | "It cannot do harm. The database login can only read. On every push, CI attacks it as if the model were taken over: 40 hostile queries, no breach." |
| 1:50 | Two windows, a manager and an admin key: "List customer names and emails", then Approve | "Personal data is hidden from the model. A manager can get it, after someone else approves." |
| 2:15 | Terminal: the onboard command on two CSV files | "Your own data takes one command. It finds types and links, and tells you what it was not sure about." |
| 2:35 | The results table in the README | "I publish the failures as well: 54% on the hard BIRD benchmark, with its confidence interval, and what I learned from it." |
| 2:50 | The repository | "Code, evaluations and the write-up are in the link." |

The approval scene needs a server with two keys (`new-key max manager`, `new-key ada admin`). The public
demo has no sign-in, so record that part on your own machine.
