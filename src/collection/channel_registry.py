"""Channel registry: which channels count as ORIGINAL sources of an influencer's speech.

Rule: only channels that produce the appearance themselves (podcast/show, media outlet,
brokerage/exchange, or the influencer's own channel) are sources. Clip, re-upload,
compilation and third-party commentary channels are excluded - they repeat or describe
the speech with a different (later) publication date.

Hand-curated decisions live in CURATED below (reviewed 2026-10-02); every other channel
seen in discovery defaults to `clipper_or_other` (excluded). Re-run after adding people.

Output: data/raw/channel_registry.csv
"""
import pandas as pd

from yt_client import ROOT, now_utc

# channel title (as shown on YouTube): (category, decision, reason)
#   decision: include | exclude | check   (check = a human must look before pulling)
CURATED = {
    # podcasts / interview shows
    "Leon Hartono": ("podcast", "include", "Leon Hartono - recurring host of P7 episodes"),
    "Traders Family": ("podcast", "include", "Traders Family - original 'P7 x Tito' episode"),
    "Folknomics | #1 Fintainment": ("podcast", "include", "Folknomics - own podcast series (#102)"),
    "Rakyat Mimpi Kaya": ("reupload", "exclude", "Rakyat Mimpi Kaya - re-upload, not original (confirmed by user 2026-10-02)"),
    "The Puppet Master": ("podcast", "include", "The Puppet Master - own podcast (TPS episodes)"),
    "Daging Talk - (NAT) Need A Talk": ("podcast", "include", "Daging Talk (NAT) - own podcast"),
    "Leo Giovanni": ("podcast", "include", "Leo Giovanni - hosts The Inner Circle podcast episode"),
    "Zeplin Nanda Pratama": ("podcast", "include", "Zeplin Nanda Pratama - own 103m interview with 'Ko P7'"),
    "kasisolusi": ("podcast", "include", "kasisolusi - own podcast"),
    "Andreas Tobing": ("podcast", "include", "Andreas Tobing - own podcast (BLP #12)"),
    "Salam Sukses": ("clipper", "exclude", "Salam Sukses - recap channel of other podcasts (confirmed by user 2026-10-02)"),
    "Ceritasultan": ("podcast", "include", "Ceritasultan - original interviews (confirmed by user 2026-10-02)"),
    # media
    "IDX CHANNEL": ("media", "include", "IDX CHANNEL - THE FUNDAMENTALS (full episode + segments)"),
    "IDX Channel Insight": ("media", "include", "IDX Channel Insight - re-air of THE FUNDAMENTALS (duplicate of IDX CHANNEL)"),
    "Liputan6": ("media", "include", "Liputan6 - CUANOMIX"),
    # brokerages
    "Sucor Sekuritas": ("brokerage", "include", "Sucor Sekuritas - official"),
    "Mirae Asset Sekuritas": ("brokerage", "include", "Mirae Asset Sekuritas - official"),
    "Maybank Sekuritas": ("brokerage", "include", "Maybank Sekuritas - official (TIGER TALK)"),
    "Indo Premier": ("brokerage", "include", "Indo Premier - official (Market Minds)"),
    # added 2026-10-15 (P5 pass)
    "Emir Parengkuan": ("own", "include", "P5 - influencer's own channel"),
    "Mudacumasekali": ("podcast", "include", "Mudacumasekali - own podcast (450k subs)"),
    "Big Alpha": ("podcast", "include", "Big Alpha - 'Unfiltered' interview show"),
    "Theresa Learns": ("podcast", "include", "Theresa Learns - #UnscriptedbyTheresa own show"),
    "Raditya Dika": ("podcast", "include", "Raditya Dika - own podcast"),
    "Timothy Ronald": ("podcast", "include", "P6 - own podcast"),
    "SUARA BERKELAS": ("podcast", "include", "SUARA BERKELAS - own podcast"),
    "Tom MC Ifle": ("podcast", "include", "Tom MC Ifle - own podcast"),
    "KSPM FEB UI": ("event", "include", "KSPM FEB UI - student capital-market club, Marketalks recordings"),
    "Stockbit": ("brokerage", "include", "Stockbit - official"),
    "Ajaib Investasi | Saham-Reksadana-Kripto-Saham AS": ("brokerage", "include", "Ajaib - official"),
    "TAMPANS CHANNEL": ("brokerage", "include", "TAMPANS - Panin Sekuritas official"),
    "MIFX": ("brokerage", "include", "MIFX - official broker channel (Trading Theories)"),
    "CM-Saham": ("reupload", "exclude", "CM-Saham - 1.7k-sub channel re-posting a Sucor Sekuritas session"),
    "Dikabarkan": ("clipper", "exclude", "Dikabarkan - clip tagged [TAMPANS CH]"),
    "Salam Sukses 2026": ("clipper", "exclude", "Salam Sukses 2026 - recap/clip channel"),
    # added 2026-10-15 (P2 pass)
    "Rivan Kurniawan": ("own", "include", "P2 - influencer's own channel"),
    "Bareksa": ("brokerage", "include", "Bareksa - investment platform official"),
    "Sinarmas Sekuritas": ("brokerage", "include", "Sinarmas Sekuritas - official"),
    "Moduit Digital Indonesia": ("brokerage", "include", "Moduit - investment platform official (webinars)"),
    "Hermanto Tanoko": ("podcast", "include", "Hermanto Tanoko - own podcast"),
    "Fellexandro Ruby": ("podcast", "include", "Fellexandro Ruby - own podcast (OG series)"),
    "Rory Asyari": ("podcast", "include", "Rory Asyari - journalist's own interview show"),
    "KaisarTV": ("podcast", "include", "KaisarTV - own finance show"),
    "Cuap Cuap Cuan": ("podcast", "include", "Cuap Cuap Cuan - own podcast"),
    "Ecommurz": ("media", "include", "Ecommurz - business media"),
    "Diskartes": ("media", "include", "Diskartes - personal-finance media"),
    "NALAR TV INDONESIA": ("media", "check", "NALAR TV INDONESIA - unclear if original interview"),
    "Hamdi Hassyarbaini": ("commentary", "check", "Hamdi Hassyarbaini - analyst channel; interview or commentary about Rivan?"),
    # added 2026-10-15 (P3 pass)
    "Official Michael Yeoh": ("own", "include", "Official P3 - influencer's own channel (managed by an agency)"),
    "Trading with Michael Yeoh": ("own", "include", "Trading with P3 - influencer's own channel"),
    "Michael Yeoh Clip": ("clipper", "exclude", "P3 Clip - fan clip channel"),
    "Yeoh Pedia": ("clipper", "exclude", "Yeoh Pedia - clipperhub clip channel"),
    # added 2026-10-19 (collaborator's influencers)
    "Andy Senjaya": ("own", "include", "P18 - influencer's own channel"),
    "RF Channel": ("own", "include", "RF Channel - P4's own channel"),
    "Ellen May": ("own", "include", "P1 - influencer's own channel"),
    "Raymond Chin": ("own", "include", "P14 - influencer's own channel"),
    "WH Project": ("own", "include", "WH Project - P17's own channel"),
    "KONTAN TV": ("media", "include", "KONTAN TV - business media"),
    "BeritaSatu": ("media", "include", "BeritaSatu - news media"),
    "Kabar Bursa": ("media", "include", "Kabar Bursa - capital-market media"),
    "Radio Smart FM": ("media", "include", "Radio Smart FM - business radio"),
    "Tribun Kaltim Official": ("media", "include", "Tribun Kaltim - regional news media"),
    "Pluang - Aplikasi Saham, Crypto, Emas & Reksa Dana": ("brokerage", "include", "Pluang - investment platform official"),
    "InvestasiKu by Mega Capital Sekuritas": ("brokerage", "include", "Mega Capital Sekuritas - official"),
    "Gabriel Rey": ("podcast", "include", "Gabriel Rey - own podcast"),
    "Success Before 30": ("podcast", "include", "Success Before 30 - own podcast"),
    "Tonny Hermawan Adikarjo": ("podcast", "include", "Tonny Hermawan Adikarjo - own podcast"),
    "Johan Jascha": ("podcast", "include", "Johan Jascha - own podcast"),
    "Kevin Hendrawan Investing": ("podcast", "include", "Kevin Hendrawan Investing - own investing show"),
    "David Noah": ("podcast", "include", "P9 - own podcast"),
    "GBI Bethel": ("non_market", "exclude", "church channel - testimony, not market discourse"),
    "GBI WTC": ("non_market", "exclude", "church channel - testimony, not market discourse"),
    "NDC Ministry": ("non_market", "exclude", "church channel - testimony, not market discourse"),
    "TC.Tomang Chapter FGBMFI": ("non_market", "exclude", "religious fellowship channel, not market discourse"),
    "DramaBox - Tonton Drama Pendek": ("non_market", "exclude", "drama channel - wrong person (name collision)"),
    "Drama Pendek Mantap": ("non_market", "exclude", "drama channel - wrong person (name collision)"),
    "Hyper Theater": ("non_market", "exclude", "drama channel - wrong person (name collision)"),
    "HiDrama": ("non_market", "exclude", "drama channel - wrong person (name collision)"),
    "Water drama": ("non_market", "exclude", "drama channel - wrong person (name collision)"),
    "Drama Pahlawan": ("non_market", "exclude", "drama channel, not market discourse"),
    "Behind The Blocks": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "Talkback": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "HungryStock": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "Kampus Saham": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "IDEACLOUD": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "Today's Message": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "RAHASIA UANG": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "Sadar Saham": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "Prasetiya Mulya Publishing": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "Asosiasi Kspm/kspms seluruh Indonesia": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "NSRProject01": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "TERBIT": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "Simply Truth ID": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "theresia prilandika": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "Angelo Michel": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "Ikhwan Reza": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "Bayu Maulana": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "Hendy Santoso": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "VLOG FOREX | PRICE ACTION NUSANTARA": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    "The Master Investor Podcast with Wilfred Frost": ("unreviewed", "check", "collaborator source - confirm original vs clip"),
    # added 2026-10-24 (P8 + P13 pass); corrects earlier church-channel exclusions
    "Andry Hakim": ("own", "include", "P8 - influencer's own channel"),
    "Stockwise": ("own_org", "include", "Stockwise - P8's education platform (name match required)"),
    "TRANSVISION OFFICIAL": ("media", "include", "TransVision - 'The Fitpost Show by Investasiku.id' guest episodes"),
    "Hariyo Ardhito": ("podcast", "include", "Hariyo Ardhito - own podcast"),
    "Samuel Christ": ("podcast", "include", "Samuel Christ - own podcast"),
    "Theo Derick": ("podcast", "include", "P12 - own podcast"),
    "Mandiri Sekuritas": ("brokerage", "include", "Mandiri Sekuritas - official"),
    "Today's Message": ("podcast", "include", "Today's Message - TM Podcast, hosts P13"),
    "IDEACLOUD": ("event", "include", "IdeaCloud - talk/event channel, P13 30-year talk"),
    "Prasetiya Mulya Publishing": ("event", "include", "Prasetiya Mulya - university seminar with P13"),
    "GBI Bethel": ("event", "include", "church investing seminar with P13 (his own speech on investing)"),
    "GBI Bethel Tasik": ("event", "include", "church investing seminar with P13"),
    "GBI WTC": ("event", "include", "church stock seminar with P13"),
    "NDC Ministry": ("event", "include", "NDC Podcast with P13 on finances"),
    "TC.Tomang Chapter FGBMFI": ("event", "include", "fellowship seminar 'Spirit Filled Investing' with P13"),
    "CNBC Indonesia": ("media", "check", "CNBC Indonesia - news reports vs interviews; confirm the person speaks"),
    "KATATALKINC": ("podcast", "check", "KATATALKINC - 'P8: ...' series; confirm original interview"),
    "DeepseekStockmarket": ("podcast", "check", "Deeptalk sessions with P8; confirm original"),
    "The Wise Investor": ("podcast", "check", "mix of Sucor re-upload and own interview"),
    "SELALU SERU": ("reupload", "exclude", "re-upload of TransVision episodes (duplicate)"),
    "Bloomberg Technoz": ("news_about", "exclude", "news about the person, not his speech"),
    "LAMPU ALADIN IDX": ("clipper", "exclude", "seminar re-uploads and stock commentary"),
    "BACA SAHAM": ("commentary", "exclude", "analyst channel talking ABOUT P13"),
    "Legia Financial": ("commentary", "exclude", "annual-report commentary channel using his name as tag"),
    "Trading for Better Life": ("commentary", "exclude", "portfolio-tracking commentary about P13"),
    "RAHASIA UANG": ("commentary", "exclude", "commentary about P13"),
    "Sadar Saham": ("commentary", "exclude", "commentary about P13"),
    "GoStockLearn": ("clipper", "exclude", "clip of a live session"),
    "Rudiyanto - RViews": ("commentary", "exclude", "financial planner answering questions about him"),
    "CliperSW": ("clipper", "exclude", "clip channel of Stockwise content"),
    "Masterclass Saham": ("reseller", "exclude", "Stockwise promo reseller"),
    # added 2026-10-24: generalist creators, own channel counted but filtered to market-related titles
    "Theo Derick": ("own", "include", "P12 - own channel (market-related titles only)"),
    "Timothy Ronald": ("own", "include", "P6 - own channel (market-related titles only)"),
    # explicit exclusions worth documenting
    "Putu yogi hayadi": ("clipper", "exclude", "Putu yogi hayadi - re-cut segments of other channels' podcasts"),
    "Rusmianto Channel": ("clipper", "exclude", "Rusmianto Channel - clips of Traders Family"),
    "Satu Persen": ("clipper", "exclude", "'Satu Persen' (@randyklau-x6o) - not the official Satu Persen channel"),
    "johannes liong": ("commentary", "exclude", "johannes liong - talks ABOUT P7, not his own speech"),
    "Arif TW Saham Syariah": ("commentary", "exclude", "Arif TW - commentary on P7's statements"),
}


def main():
    v = pd.read_parquet(ROOT / "data/raw/youtube_videos_raw.parquet")
    ch = (v.groupby(["channel_id", "channel_title"]).size().rename("n_videos_found").reset_index())
    rows = []
    for r in ch.itertuples():
        cat, dec, why = CURATED.get(r.channel_title.strip(), ("clipper_or_other", "exclude",
                                                    "default: not an original source"))
        rows.append(dict(channel_id=r.channel_id, channel_title=r.channel_title.strip(),
                         category=cat, decision=dec, reason=why,
                         n_videos_found=r.n_videos_found, reviewed_at=now_utc()))
    reg = pd.DataFrame(rows)
    unmatched = set(CURATED) - set(reg.channel_title)
    out = ROOT / "data/raw/channel_registry.csv"
    reg.sort_values(["decision", "category", "n_videos_found"], ascending=[False, True, False]) \
       .to_csv(out, index=False, encoding="utf-8")
    print(reg.decision.value_counts().to_string())
    if unmatched:
        print("WARNING curated titles not found:", unmatched)


if __name__ == "__main__":
    main()
