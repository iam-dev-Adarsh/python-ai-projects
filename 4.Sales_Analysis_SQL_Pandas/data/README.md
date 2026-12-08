# Data

This project uses the **UCI Online Retail** dataset (541,909 rows of real
invoices from a UK online shop, Dec 2010 - Dec 2011, 38 countries).

It is not checked into git because it is 46 MB of spreadsheet. Get it:

```
curl -L -o online_retail.zip "https://archive.ics.uci.edu/static/public/352/online+retail.zip"
python -c "import zipfile; zipfile.ZipFile('online_retail.zip').extractall('.')"
```

That drops `Online Retail.xlsx` in this folder. Source:
https://archive.ics.uci.edu/dataset/352/online+retail (CC BY 4.0).
