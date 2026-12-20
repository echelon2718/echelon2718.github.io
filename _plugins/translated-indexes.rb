# Keep English links on the same archive, tag or category.
module Jekyll
  class TranslatedIndexes < Generator
    safe true
    def generate(site)
      %w[archives categories tags].each do |name|
        index(site, name, name.capitalize, 'group' => name)
        next if name == 'archives'
        site.public_send(name).each_key do |term|
          path = "#{name}/#{Jekyll::Utils.slugify(term)}"
          index(site, path, term, 'term' => term, 'taxonomy' => name)
        end
      end
    end

    def index(site, path, label, data)
      page = PageWithoutAFile.new(site, site.source, "en/#{path}", 'index.html')
      page.data.merge!('layout' => 'directory', 'lang' => 'en', 'title' => label,
                       'permalink' => "/en/#{path}/")
      page.data.merge!(data)
      site.pages << page
    end
  end
end
