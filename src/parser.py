import cianparser
import pandas as pd
import time
import os


def collection_by_rooms(rooms, end_page=5):
    '''Collects ads for apartments by number of rooms.'''
    print(f"\nCollect {rooms} - number of rooms apartments (pages: {end_page})...")

    parser = cianparser.CianParser(location='Москва')

    data = parser.get_flats(
        deal_type='sale',
        rooms=rooms,
        with_saving_csv=False,
        additional_settings={
            'start_page': 1,
            'end_page' : end_page
        }
    )

    return data

def run_parser(end_page=5):
    '''Collect data for all apartments types and save it in ONE CSV file'''
    all_data = []
    room_types = ['studio', 1, 2, 3, 4]

    for rooms in room_types:
        data = collection_by_rooms(rooms, end_page=end_page)
        all_data.extend(data)
        print(f'Total collected: {len(all_data)} announcements')
        time.sleep(5)

    df = pd.DataFrame(all_data)

    os.makedirs('data/raw', exist_ok=True)
    output_path = 'data/raw/moscow_raw.csv'
    df.to_csv(output_path, index=False, encoding='utf-8-sig')

    print(f'\nReady! Total: {len(df)} announcements.')
    print(f'File saved: {output_path}')

    return df


if __name__ == "__main__":
    df = run_parser(end_page=2)
    print(df.head())