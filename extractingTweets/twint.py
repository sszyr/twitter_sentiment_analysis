import dataclasses
import googletransx
import bs4
import async_timeout
import aiohttp
import fake_useragent
import elasticsearch
import pandas

import twint

import nest_asyncio
nest_asyncio.apply()


def _get_tweets_json(self):
    b = twint.Config()
    b.Search = ['istanbul sözleşmesi']
    # a.Since = "2021-03-21"
    # a.Until = "2021-02-20"

    b.Lang = 'tr'
    b.Limit = 200
    b.Count = True
    b.Store_json = True
    b.Output = "./pozitifibololsun.json"

    twint.run.Search(b)

if __name__ in "__main__":
    _get_tweets_json()