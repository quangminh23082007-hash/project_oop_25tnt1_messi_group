"""Canonical genres remain distinct from legacy display categories."""
import unittest
from src.contracts.exceptions import DataValidationError
from src.models.pretrained import PretrainedRecommender


class CatalogGenreTests(unittest.TestCase):
    def model(self,row):
        obj=PretrainedRecommender()
        obj._item_map={'g0':0};obj._items=('g0',)
        obj._catalog=PretrainedRecommender._validate_catalog({'g0':row})
        obj._catalog_lookup=None
        return obj

    def test_explicit_canonical_fields_reach_shared_game_dto(self):
        game=self.model({'title':'Game','genres':['Action','Co-op'], 'categories':['Legacy'],
                         'price':0,'developer':'Team'}).get_game_details('g0')
        self.assertEqual(game.genres,('Action','Co-op'))
        self.assertEqual(game.price,0)
        self.assertEqual(game.developer,'Team')

    def test_legacy_categories_are_not_silently_relabelled(self):
        game=self.model({'title':'Game','categories':['Single-player']}).get_game_details('g0')
        self.assertEqual(game.genres,())
        self.assertIsNone(game.price)
        self.assertEqual(game.developer,'Unknown')

    def test_malformed_canonical_metadata_fails_on_loading(self):
        for patch in ({'genres':None},{'genres':'Action'},{'genres':[None]},{'genres':[' ']},
                      {'price':True},{'price':-1},{'price':float('nan')},{'price':'free'},
                      {'developer':None},{'developer':''}):
            with self.subTest(patch=patch):
                with self.assertRaises(DataValidationError):self.model(dict(title='Game',**patch))


if __name__=='__main__':unittest.main()
